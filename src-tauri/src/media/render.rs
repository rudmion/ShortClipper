//! The rendering pipeline: turns a source video + clip plan + style settings
//! into final MP4 files, reporting progress through Tauri events.

use crate::config::{resolve_output_dir, AppConfig};
use crate::error::{AppError, AppResult};
use crate::media::analyze;
use crate::media::background::{self, BackgroundConfig};
use crate::media::process;
use crate::media::progress;
use crate::media::segment::ClipPlan;
use crate::media::subtitle::{self, SubtitleCue, SubtitlePosition, SubtitleStyle};
use crate::media::tools;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tauri::AppHandle;

const VALID_PRESETS: &[&str] = &[
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
];

/// Shared with the frontend through `cancel_render`.
#[derive(Default)]
pub struct RenderControl {
    pub cancelled: AtomicBool,
}

impl RenderControl {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn reset(&self) {
        self.cancelled.store(false, Ordering::SeqCst);
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubtitleRender {
    pub srt_path: String,
    pub style: SubtitleStyle,
    pub position: SubtitlePosition,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderRequest {
    pub source_path: String,
    pub clips: Vec<ClipPlan>,
    pub output_dir: Option<String>,
    /// Base file name, `{index}` is replaced with the zero padded clip number.
    pub filename_pattern: String,
    pub subtitles: Option<SubtitleRender>,
    pub background: BackgroundConfig,
    /// 0 → use the source resolution.
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub crf: u32,
    pub preset: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OutputFile {
    pub path: String,
    pub name: String,
    pub duration: f64,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderSummary {
    pub output_dir: String,
    pub files: Vec<OutputFile>,
    pub elapsed_ms: u64,
    pub clip_count: u32,
}

fn normalize_preset(raw: &str) -> &str {
    let trimmed = raw.trim();
    VALID_PRESETS
        .iter()
        .copied()
        .find(|p| p.eq_ignore_ascii_case(trimmed))
        .unwrap_or("veryfast")
}

fn has_overlapping_cue(cues: &[SubtitleCue], clip: &ClipPlan) -> bool {
    cues.iter().any(|cue| {
        let start = cue.start - clip.start;
        let end = cue.end - clip.start;
        end > 0.0
            && start < clip.duration
            && (end.min(clip.duration) - start.max(0.0)) >= 0.05
    })
}

pub fn render(
    app: &AppHandle,
    request: &RenderRequest,
    cfg: &AppConfig,
    work_dir: &Path,
    control: &RenderControl,
) -> AppResult<RenderSummary> {
    control.reset();

    if request.source_path.trim().is_empty() {
        return Err(AppError::invalid_input("Source video path is empty."));
    }
    if request.clips.is_empty() {
        return Err(AppError::invalid_input("There are no clips to render."));
    }

    let ffmpeg = tools::ffmpeg(&cfg.tool_paths)?;
    let started = Instant::now();

    progress::emit(app, "preparing", 0.0, "Analyzing source video…");
    let info = analyze::analyze(Path::new(&request.source_path), &cfg.tool_paths)?;

    let canvas_w = if request.canvas_width > 0 {
        request.canvas_width
    } else {
        info.width
    };
    let canvas_h = if request.canvas_height > 0 {
        request.canvas_height
    } else {
        info.height
    };
    if canvas_w == 0 || canvas_h == 0 {
        return Err(AppError::invalid_input(
            "Could not determine output video dimensions.",
        ));
    }

    let preset = normalize_preset(&request.preset);

    // Output folder: explicit request wins, then persisted config, then Desktop.
    let output_dir = match request.output_dir.as_ref().filter(|d| !d.trim().is_empty()) {
        Some(dir) => {
            let path = PathBuf::from(dir);
            std::fs::create_dir_all(&path).map_err(|err| {
                AppError::new(
                    "output_unavailable",
                    format!("Cannot create output folder `{}`: {err}", path.display()),
                )
                .with_hint("Pick a different output folder in the settings panel.")
            })?;
            path
        }
        None => resolve_output_dir(cfg)?,
    };

    // Parse subtitles once; each clip gets its own time-shifted .ass.
    let cues = match &request.subtitles {
        Some(sub) => {
            let content = std::fs::read_to_string(&sub.srt_path).map_err(|err| {
                AppError::new(
                    "subtitle_missing",
                    format!("Subtitle file unreadable: {}", sub.srt_path),
                )
                .with_hint(format!("Re-generate subtitles ({err})."))
            })?;
            let cues = subtitle::parse_srt(&content);
            if cues.is_empty() {
                return Err(AppError::new(
                    "subtitle_missing",
                    "The subtitle file contains no cues.",
                ));
            }
            progress::emit(app, "preparing", 10.0, "Subtitles loaded");
            cues
        }
        None => Vec::new(),
    };

    std::fs::create_dir_all(work_dir)?;

    let clip_count = request.clips.len() as u32;
    let mut files = Vec::with_capacity(request.clips.len());

    for (position, clip) in request.clips.iter().enumerate() {
        if control.is_cancelled() {
            return Err(AppError::new("cancelled", "Rendering was cancelled."));
        }

        let index = position as u32;
        let base_percent = (position as f32 / clip_count as f32) * 100.0;

        progress::emit_clip(
            app,
            "rendering",
            base_percent,
            format!("Preparing clip {} of {clip_count}", index + 1),
            index + 1,
            clip_count,
        );

        // Per-clip subtitle file with clip-local timestamps; skip when no cue
        // overlaps this clip window.
        let ass_path = match (&request.subtitles, has_overlapping_cue(&cues, clip)) {
            (Some(sub), true) => {
                let path = work_dir.join(format!("clip-{index}.ass"));
                let content = subtitle::cues_to_ass(
                    &cues,
                    clip,
                    &sub.style,
                    &sub.position,
                    canvas_w,
                    canvas_h,
                );
                std::fs::write(&path, content)?;
                Some(path)
            }
            _ => None,
        };

        let plan = background::build(
            &request.background,
            canvas_w,
            canvas_h,
            clip.duration,
            info.fps,
            ass_path.as_deref(),
        )
        .map_err(|message| AppError::new("background_failed", message))?;

        let file_name =
            render_file_name(&request.filename_pattern, clip, &info.display_name, clip_count);
        let output_path = output_dir.join(&file_name);

        let mut args: Vec<String> = vec![
            "-hide_banner".to_string(),
            "-loglevel".to_string(),
            "error".to_string(),
            "-y".to_string(),
            "-ss".to_string(),
            format!("{:.3}", clip.start),
            "-i".to_string(),
            request.source_path.clone(),
        ];
        args.extend(plan.extra_input_args);
        args.extend([
            "-t".to_string(),
            format!("{:.3}", clip.duration),
            "-filter_complex".to_string(),
            plan.filter_complex,
            "-map".to_string(),
            "[vout]".to_string(),
            "-map".to_string(),
            "0:a?".to_string(),
            "-c:v".to_string(),
            "libx264".to_string(),
            "-preset".to_string(),
            preset.to_string(),
            "-crf".to_string(),
            request.crf.clamp(14, 34).to_string(),
            "-pix_fmt".to_string(),
            "yuv420p".to_string(),
            "-c:a".to_string(),
            "aac".to_string(),
            "-b:a".to_string(),
            "192k".to_string(),
            "-movflags".to_string(),
            "+faststart".to_string(),
            "-progress".to_string(),
            "pipe:1".to_string(),
            "-nostats".to_string(),
            output_path.display().to_string(),
        ]);

        let clip_elapsed = render_one(
            app,
            &ffmpeg,
            &args,
            clip,
            index,
            clip_count,
            base_percent,
            &output_path,
            control,
        )?;

        let size_bytes = std::fs::metadata(&output_path)
            .map(|m| m.len())
            .unwrap_or(0);
        files.push(OutputFile {
            path: output_path.display().to_string(),
            name: file_name,
            duration: clip.duration,
            size_bytes,
        });

        let _ = clip_elapsed;
    }

    if control.is_cancelled() {
        return Err(AppError::new("cancelled", "Rendering was cancelled."));
    }

    progress::emit(
        app,
        "done",
        100.0,
        format!("Finished {} clip(s)", files.len()),
    );

    Ok(RenderSummary {
        output_dir: output_dir.display().to_string(),
        files,
        elapsed_ms: started.elapsed().as_millis() as u64,
        clip_count,
    })
}

#[allow(clippy::too_many_arguments)]
fn render_one(
    app: &AppHandle,
    ffmpeg: &Path,
    args: &[String],
    clip: &ClipPlan,
    index: u32,
    clip_count: u32,
    base_percent: f32,
    output_path: &Path,
    control: &RenderControl,
) -> AppResult<u64> {
    let started = Instant::now();

    let mut child = tools::command(ffmpeg)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| AppError::new("process_failed", format!("Could not start ffmpeg: {err}")))?;

    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| AppError::internal("missing stderr pipe"))?;
    let stderr_thread = std::thread::spawn(move || {
        let mut buf = String::new();
        process::drain_lines(stderr_pipe, |line| {
            buf.push_str(line);
            buf.push('\n');
        });
        buf
    });

    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| AppError::internal("missing stdout pipe"))?;

    let span = clip.duration.max(0.001);
    let mut last_emit = -1.0f32;
    let mut cancelled = false;

    process::drain_lines(stdout_pipe, |line| {
        if cancelled {
            return;
        }
        if control.is_cancelled() {
            cancelled = true;
            let _ = child.kill();
            return;
        }
        if let Some(done) = process::out_time_seconds(line) {
            let local = ((done / span) * 100.0).clamp(0.0, 100.0) as f32;
            let overall = base_percent + (local / clip_count as f32);
            if (overall - last_emit).abs() >= 0.5 {
                last_emit = overall;
                progress::emit_clip(
                    app,
                    "rendering",
                    overall,
                    format!("Rendering clip {} of {clip_count} · {local:.0}%", index + 1),
                    index + 1,
                    clip_count,
                );
            }
        }
    });

    let status = child.wait()?;
    let stderr = stderr_thread.join().unwrap_or_default();

    if cancelled || control.is_cancelled() {
        let _ = std::fs::remove_file(output_path);
        return Err(AppError::new("cancelled", "Rendering was cancelled."));
    }

    if !status.success() {
        let _ = std::fs::remove_file(output_path);
        return Err(AppError::from_process("ffmpeg", &stderr, ""));
    }

    Ok(started.elapsed().as_millis() as u64)
}

/// `clip-{index}` → `clip-01.mp4`, with `{name}` → source file stem.
/// When rendering multiple clips and the pattern contains neither `{index}`
/// nor `{start}`, appends `-{index}` automatically to avoid overwriting.
fn render_file_name(
    pattern: &str,
    clip: &ClipPlan,
    source_name: &str,
    clip_count: u32,
) -> String {
    let stem = Path::new(source_name)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "video".to_string());
    let stem = sanitize(&stem);

    let pattern = if pattern.trim().is_empty() {
        "clip-{index}"
    } else {
        pattern.trim()
    };

    let has_unique_token = pattern.contains("{index}") || pattern.contains("{start}");

    let filled = pattern
        .replace("{index}", &format!("{:02}", clip.index + 1))
        .replace("{start}", &format!("{:.0}", clip.start))
        .replace("{duration}", &format!("{:.0}", clip.duration))
        .replace("{name}", &stem);

    let filled = sanitize(&filled);
    let mut base = if filled.is_empty() {
        format!("clip-{:02}", clip.index + 1)
    } else {
        filled
    };

    let has_mp4 = base.to_ascii_lowercase().ends_with(".mp4");
    if has_mp4 {
        base.truncate(base.len() - 4);
    }

    if clip_count > 1 && !has_unique_token {
        base = format!("{base}-{:02}", clip.index + 1);
    }

    format!("{base}.mp4")
}

fn sanitize(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .collect();
    cleaned.trim().trim_matches('.').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(index: u32, start: f64, duration: f64) -> ClipPlan {
        ClipPlan {
            index,
            start,
            duration,
            end: start + duration,
        }
    }

    #[test]
    fn render_file_name_prevents_overwrites_without_index() {
        assert_eq!(
            render_file_name("highlight", &clip(0, 0.0, 10.0), "demo.mp4", 3),
            "highlight-01.mp4"
        );
        assert_eq!(
            render_file_name("highlight.mp4", &clip(1, 10.0, 10.0), "demo.mp4", 3),
            "highlight-02.mp4"
        );
        assert_eq!(
            render_file_name("highlight", &clip(0, 0.0, 10.0), "demo.mp4", 1),
            "highlight.mp4"
        );
    }

    #[test]
    fn render_file_name_sanitizes_and_expands_tokens() {
        assert_eq!(
            render_file_name("{name}_{index}_{duration}s", &clip(2, 15.0, 20.0), "my*clip?.mp4", 4),
            "my_clip__03_20s.mp4"
        );
        assert_eq!(
            render_file_name("part-{start}", &clip(1, 30.0, 10.0), "demo.mp4", 3),
            "part-30.mp4"
        );
    }

    #[test]
    fn preset_validation_falls_back_to_veryfast() {
        assert_eq!(normalize_preset("fast"), "fast");
        assert_eq!(normalize_preset(" MEDIUM "), "medium");
        assert_eq!(normalize_preset("bogus"), "veryfast");
        assert_eq!(normalize_preset(""), "veryfast");
    }
}
