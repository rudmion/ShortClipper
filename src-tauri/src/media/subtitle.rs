//! Subtitles: speech-to-text through whisper.cpp, plus a full SRT → ASS
//! converter that owns styling and positioning (font, colours, outline,
//! background box, line spacing, margins, top/center/bottom anchor and fine
//! X/Y offsets) before ffmpeg burns the result into each clip.

use crate::config::AppConfig;
use crate::error::{AppError, AppResult};
use crate::media::progress;
use crate::media::segment::ClipPlan;
use crate::media::source;
use crate::media::tools;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;
use tauri::AppHandle;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum Anchor {
    Top,
    Center,
    Bottom,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum SubtitleAnimation {
    /// Static subtitles — no entrance effect.
    #[default]
    None,
    /// Opacity fade in.
    Fade,
    /// Slides up into place.
    SlideUp,
    /// Slides down into place.
    SlideDown,
    /// Scales up from the centre with a slight overshoot.
    Pop,
}

/// How the spoken word lights up — the ASS karaoke tag per syllable.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum HighlightAnimation {
    /// `\k` — the word snaps to the highlight colour.
    #[default]
    Instant,
    /// `\kf` — the highlight sweeps across the word while it is spoken.
    Sweep,
}

impl HighlightAnimation {
    fn karaoke_tag(self) -> &'static str {
        match self {
            HighlightAnimation::Instant => "\\k",
            HighlightAnimation::Sweep => "\\kf",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SubtitleStyle {
    pub font_family: String,
    /// Pixels at the canvas resolution.
    pub font_size: f64,
    /// `#RRGGBB`
    pub color: String,
    pub background_enabled: bool,
    /// `#RRGGBB`
    pub background_color: String,
    /// 0..1 — only used when `background_enabled`.
    pub background_opacity: f64,
    pub bold: bool,
    pub italic: bool,
    /// Extra pixels between wrapped lines (can be negative).
    pub line_spacing: f64,
    /// Wrap width of the subtitle block in canvas pixels. The horizontal
    /// margins are derived from it: `(canvas − width) / 2`.
    pub width: f64,
    /// Base vertical inset from the top/bottom edge.
    pub margin_v: f64,
    pub outline_width: f64,
    /// `#RRGGBB`
    pub outline_color: String,
    /// Entrance animation burned into every cue.
    pub animation: SubtitleAnimation,
    /// Karaoke-style word highlight driven by the speech timing.
    pub highlight_enabled: bool,
    /// `#RRGGBB` colour of the words already spoken.
    pub highlight_color: String,
    /// How a spoken word transitions into the highlight colour.
    pub highlight_animation: HighlightAnimation,
}

impl Default for SubtitleStyle {
    fn default() -> Self {
        Self {
            font_family: "Arial".to_string(),
            font_size: 48.0,
            color: "#FFFFFF".to_string(),
            background_enabled: false,
            background_color: "#000000".to_string(),
            background_opacity: 0.6,
            bold: true,
            italic: false,
            line_spacing: 4.0,
            width: 900.0,
            margin_v: 80.0,
            outline_width: 3.0,
            outline_color: "#000000".to_string(),
            animation: SubtitleAnimation::None,
            highlight_enabled: true,
            highlight_color: "#FFD60A".to_string(),
            highlight_animation: HighlightAnimation::Sweep,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubtitlePosition {
    pub anchor: Anchor,
    /// Horizontal shift from the centred position, in pixels.
    pub offset_x: f64,
    /// Vertical shift, positive moves down.
    pub offset_y: f64,
}

impl Default for SubtitlePosition {
    fn default() -> Self {
        Self {
            anchor: Anchor::Bottom,
            offset_x: 0.0,
            offset_y: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenerateSubtitlesRequest {
    pub source_path: String,
    /// Original URL of a link source whose file isn't downloaded yet — only
    /// the audio track is fetched for transcription in that case.
    #[serde(default)]
    pub url: Option<String>,
    /// Source video length, used for progress percentages.
    pub video_duration: f64,
    /// BCP-47 / whisper language code; empty or `auto` detects automatically.
    pub language: Option<String>,
    /// Overrides the configured whisper.cpp model path.
    pub model_path: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SubtitleTrack {
    pub srt_path: String,
    pub cue_count: usize,
    pub language: String,
    pub engine: String,
}

// ---------------------------------------------------------------------------
// Speech to text
// ---------------------------------------------------------------------------

pub fn generate(
    app: &AppHandle,
    request: &GenerateSubtitlesRequest,
    cfg: &AppConfig,
    work_dir: &Path,
) -> AppResult<SubtitleTrack> {
    // A link source may not be on disk yet: whisper only needs audio, so
    // fetch just that track instead of the whole video.
    let fetched;
    let input: &Path = {
        let local = Path::new(&request.source_path);
        if local.is_file() {
            local
        } else if let Some(url) = request
            .url
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty())
        {
            progress::emit(app, "preparing", 0.0, "Готовим аудио для субтитров…");
            fetched = source::fetch_audio(app, url, work_dir, cfg)?;
            &fetched
        } else {
            return Err(AppError::new(
                "invalid_source",
                format!("Source not found: {}", request.source_path),
            ));
        }
    };

    let ffmpeg = tools::ffmpeg(&cfg.tool_paths)?;
    if tools::whisper(&cfg.tool_paths).is_err() {
        progress::emit(app, "preparing", 10.0, "Скачиваем whisper.cpp…");
    }
    let whisper = tools::ensure_whisper(&cfg.tool_paths)?;

    std::fs::create_dir_all(work_dir)?;
    let audio_path = work_dir.join("speech.wav");
    let base_path = work_dir.join("transcript");

    // Clean stale speech/SRT artifacts from previous runs so `find_srt` can
    // never accidentally pick up an old transcript.
    clean_stale_subtitles(work_dir, &audio_path);

    // 1. Mono 16 kHz WAV — the format whisper models expect.
    progress::emit(app, "extracting", 0.0, "Extracting audio…");
    let extract_args = vec![
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-y".to_string(),
        "-i".to_string(),
        input.display().to_string(),
        "-vn".to_string(),
        "-ac".to_string(),
        "1".to_string(),
        "-ar".to_string(),
        "16000".to_string(),
        "-c:a".to_string(),
        "pcm_s16le".to_string(),
        audio_path.display().to_string(),
    ];
    let extract = tools::command(&ffmpeg).args(&extract_args).output()?;
    if !extract.status.success() {
        return Err(AppError::from_process(
            "ffmpeg",
            &String::from_utf8_lossy(&extract.stderr),
            "",
        ));
    }
    progress::emit(app, "extracting", 100.0, "Audio extracted");

    // 2. Transcribe.
    let language = request
        .language
        .as_deref()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto"))
        .map(str::to_string);

    let model_opt = request
        .model_path
        .as_deref()
        .or(cfg.whisper_model.as_deref());
    let is_default_model = model_opt.map(|m| m.trim().is_empty()).unwrap_or(true);
    let default_model_path = crate::config::config_dir()
        .join("models")
        .join("ggml-base.bin");
    if is_default_model && is_whisper_cpp(&whisper) && !default_model_path.is_file() {
        progress::emit(
            app,
            "preparing",
            50.0,
            "Скачиваем модель Whisper (ggml-base.bin)…",
        );
    }

    let (engine, args) = build_whisper_command(
        &whisper,
        &audio_path,
        &base_path,
        work_dir,
        model_opt,
        language.as_deref(),
    )?;

    progress::emit(app, "transcribing", 0.0, "Transcribing speech…");

    let last_percent = Arc::new(AtomicI32::new(-1));
    let emit_progress = |app: &AppHandle, last: &AtomicI32, line: &str| {
        if let Some(percent) = parse_whisper_progress(line) {
            let rounded = percent.round() as i32;
            let prev = last.load(Ordering::Relaxed);
            if rounded > prev {
                last.store(rounded, Ordering::Relaxed);
                progress::emit(
                    app,
                    "transcribing",
                    percent,
                    format!("Transcribing {percent:.0}%"),
                );
            }
        }
    };

    let stderr_app = app.clone();
    let stderr_last = Arc::clone(&last_percent);
    let stdout_last = Arc::clone(&last_percent);
    let result = crate::media::process::spawn_streaming_with_stderr(
        &whisper,
        &args,
        &[],
        &mut |line| emit_progress(app, &stdout_last, line),
        move |line| emit_progress(&stderr_app, &stderr_last, line),
    )?;

    if !result.status.success() {
        return Err(AppError::from_process(&engine, &result.stderr, "").with_hint(
            "Check the whisper binary and model path in Settings → Tools, or disable subtitles.",
        ));
    }

    // 3. Locate the produced SRT.
    let srt_path = [
        base_path.with_extension("srt"),
        work_dir.join("transcript.srt"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .or_else(|| find_srt(work_dir))
    .ok_or_else(|| {
        AppError::new(
            "transcription_failed",
            "Whisper finished but no .srt file was produced.",
        )
        .with_hint("Make sure the clip actually contains speech.")
    })?;

    let content = std::fs::read_to_string(&srt_path)?;
    let cues = parse_srt(&content);
    if cues.is_empty() {
        return Err(
            AppError::new("no_speech", "No speech was detected in this video.")
                .with_hint("Disable subtitles or use a video with dialogue."),
        );
    }

    progress::emit(app, "transcribing", 100.0, "Subtitles ready");

    Ok(SubtitleTrack {
        srt_path: srt_path.display().to_string(),
        cue_count: cues.len(),
        language: language.unwrap_or_else(|| "auto".to_string()),
        engine,
    })
}

fn clean_stale_subtitles(work_dir: &Path, audio_path: &Path) {
    let _ = std::fs::remove_file(audio_path);
    if let Ok(entries) = std::fs::read_dir(work_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file()
                && path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("srt"))
            {
                let _ = std::fs::remove_file(path);
            }
        }
    }
}

fn is_whisper_cpp(whisper: &Path) -> bool {
    let file_name = whisper
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let stem = file_name.strip_suffix(".exe").unwrap_or(file_name.as_str());
    stem.contains("whisper-cli") || stem.contains("whisper-cpp") || stem == "main"
}

fn build_whisper_command(
    whisper: &Path,
    audio: &Path,
    base: &Path,
    work_dir: &Path,
    model: Option<&str>,
    language: Option<&str>,
) -> AppResult<(String, Vec<String>)> {
    if is_whisper_cpp(whisper) {
        let model_path = resolve_model_path(model)?;
        return Ok(build_whisper_cpp_args(audio, base, &model_path, language));
    }

    // OpenAI-style `whisper` CLI: positional audio, flags for output.
    let model_name = model
        .map(model_display_name)
        .unwrap_or_else(|| "base".to_string());
    let mut args = vec![
        audio.display().to_string(),
        "--model".to_string(),
        model_name,
        "--output_format".to_string(),
        "srt".to_string(),
        "--output_dir".to_string(),
        work_dir.display().to_string(),
        "--verbose".to_string(),
        "False".to_string(),
    ];
    if let Some(lang) = language {
        args.push("--language".to_string());
        args.push(lang.to_string());
    }
    Ok(("whisper".to_string(), args))
}

fn build_whisper_cpp_args(
    audio: &Path,
    base: &Path,
    model_path: &Path,
    language: Option<&str>,
) -> (String, Vec<String>) {
    let args = vec![
        "-m".to_string(),
        model_path.display().to_string(),
        "-f".to_string(),
        audio.display().to_string(),
        "-osrt".to_string(),
        "-of".to_string(),
        base.display().to_string(),
        "-pp".to_string(),
        "-l".to_string(),
        language.unwrap_or("auto").to_string(),
    ];
    ("whisper.cpp".to_string(), args)
}

/// `ggml-base.bin` → `base`, `/models/medium.bin` → `medium`.
fn model_display_name(model: &str) -> String {
    let stem = Path::new(model)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| model.to_string());
    stem.strip_prefix("ggml-")
        .map(str::to_string)
        .unwrap_or(stem)
}

/// Resolve the GGML model for whisper.cpp, defaulting to
/// `<config dir>/models/ggml-base.bin`. When the default model is missing it is
/// downloaded once so transcription works out of the box.
fn resolve_model_path(model: Option<&str>) -> AppResult<PathBuf> {
    let is_default = model.map(|m| m.trim().is_empty()).unwrap_or(true);
    let path = match model {
        Some(raw) if !raw.trim().is_empty() => PathBuf::from(raw),
        _ => crate::config::config_dir()
            .join("models")
            .join("ggml-base.bin"),
    };

    if path.is_file() {
        return Ok(path);
    }

    if is_default {
        if let Some(fetched) = provision_model(&path) {
            return Ok(fetched);
        }
    }

    Err(AppError::new(
        "model_missing",
        format!("Whisper model not found: {}", path.display()),
    )
    .with_hint(
        "Download ggml-base.bin from https://huggingface.co/ggerganov/whisper.cpp \
         and put it in Settings → Tools → Model path.",
    ))
}

/// Downloads the default GGML model into `target` when the network allows it.
fn provision_model(target: &Path) -> Option<PathBuf> {
    let parent = target.parent()?;
    std::fs::create_dir_all(parent).ok()?;
    let url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin";
    if crate::media::tools::download_to(url, target) && target.is_file() {
        Some(target.to_path_buf())
    } else {
        None
    }
}

fn parse_whisper_progress(line: &str) -> Option<f32> {
    let lower = line.to_ascii_lowercase();
    if !lower.contains("progress") {
        return None;
    }
    let value = lower.split('=').nth(1)?.trim().trim_end_matches('%');
    let parsed: f32 = value.parse().ok()?;
    Some(
        if parsed <= 1.0 {
            parsed * 100.0
        } else {
            parsed
        }
        .clamp(0.0, 100.0),
    )
}

fn find_srt(dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| {
            p.extension()
                .map(|e| e.eq_ignore_ascii_case("srt"))
                .unwrap_or(false)
        })
}

// ---------------------------------------------------------------------------
// SRT parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SubtitleCue {
    pub start: f64,
    pub end: f64,
    pub lines: Vec<String>,
}

pub fn parse_srt(content: &str) -> Vec<SubtitleCue> {
    let stripped = content.strip_prefix('\u{feff}').unwrap_or(content);
    let normalized = stripped.replace("\r\n", "\n").replace('\r', "\n");
    let mut cues = Vec::new();

    for block in normalized.split("\n\n") {
        let mut lines = block.lines().map(str::trim).filter(|l| !l.is_empty());
        let mut start = None;
        let mut end = None;
        let mut text: Vec<String> = Vec::new();

        for line in lines.by_ref() {
            if let Some((a, b)) = line.split_once("-->") {
                start = parse_timestamp(a.trim());
                end = parse_timestamp(b.trim());
                break;
            }
        }
        // Every remaining non-empty line after `-->` is dialogue text
        // (including numeric lines like "2026" or "100").
        for line in lines {
            text.push(line.to_string());
        }

        if let (Some(s), Some(e)) = (start, end) {
            if e > s && !text.is_empty() {
                cues.push(SubtitleCue {
                    start: s,
                    end: e,
                    lines: text,
                });
            }
        }
    }
    cues
}

fn parse_timestamp(raw: &str) -> Option<f64> {
    // `00:00:03,500` — the comma is the millisecond separator.
    let raw = raw.trim().replace(',', ".");
    let parts: Vec<&str> = raw.split(':').collect();
    if parts.len() != 3 {
        return None;
    }
    let hours: f64 = parts[0].parse().ok()?;
    let minutes: f64 = parts[1].parse().ok()?;
    let seconds: f64 = parts[2].parse().ok()?;
    Some(hours * 3600.0 + minutes * 60.0 + seconds)
}

// ---------------------------------------------------------------------------
// ASS generation (styling + positioning + per-clip time shifting)
// ---------------------------------------------------------------------------

const REFERENCE_LINE_HEIGHT: f64 = 1.3;

/// Build a burn-in ready `.ass` file for one clip.
///
/// `clip` shifts cue timestamps into clip-local time and drops cues that fall
/// outside the window.
pub fn cues_to_ass(
    cues: &[SubtitleCue],
    clip: &ClipPlan,
    style: &SubtitleStyle,
    position: &SubtitlePosition,
    canvas_w: u32,
    canvas_h: u32,
) -> String {
    let font_size = style.font_size.max(6.0);
    let line_height = font_size * REFERENCE_LINE_HEIGHT + style.line_spacing;

    let canvas_w_f = canvas_w as f64;
    let canvas_h_f = canvas_h as f64;
    // The configured wrap width becomes symmetric horizontal margins — the
    // exact inverse of what the preview lets you drag.
    let margin_h = ((canvas_w_f - style.width.max(0.0)) / 2.0).clamp(0.0, canvas_w_f / 2.0);

    let base = ass_color(&style.color, 0);
    let outline = ass_color(&style.outline_color, 0);
    // ASS karaoke semantics: PrimaryColour is the word currently being spoken
    // (the highlight), SecondaryColour the words still waiting for their turn.
    let (primary, secondary) = if style.highlight_enabled {
        (ass_color(&style.highlight_color, 0), base.clone())
    } else {
        (base.clone(), base.clone())
    };
    let (border_style, back) = if style.background_enabled {
        let alpha = ((1.0 - style.background_opacity.clamp(0.0, 1.0)) * 255.0).round() as u8;
        (3, ass_color(&style.background_color, alpha))
    } else {
        (1, ass_color("#000000", 255))
    };

    let bold = if style.bold { -1 } else { 0 };
    let italic = if style.italic { -1 } else { 0 };

    let mut out = String::with_capacity(4096);
    out.push_str("[Script Info]\n");
    out.push_str("ScriptType: v4.00+\n");
    out.push_str(&format!("PlayResX: {canvas_w}\n"));
    out.push_str(&format!("PlayResY: {canvas_h}\n"));
    out.push_str("WrapStyle: 0\n");
    out.push_str("ScaledBorderAndShadow: yes\n\n");

    out.push_str("[V4+ Styles]\n");
    out.push_str(
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, \
OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, \
Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n",
    );
    out.push_str(&format!(
        "Style: Default,{},{:.0},{},{},{},{},{bold},{italic},0,0,100,100,0,0,{border_style},\
{:.1},0,5,{:.0},{:.0},{:.0},1\n\n",
        sanitize_font(&style.font_family),
        font_size,
        primary,
        secondary,
        outline,
        back,
        style.outline_width.max(0.0),
        margin_h,
        margin_h,
        style.margin_v.max(0.0),
    ));

    out.push_str("[Events]\n");
    out.push_str(
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
    );

    let alignment = match position.anchor {
        Anchor::Top => 8,
        Anchor::Center => 5,
        Anchor::Bottom => 2,
    };
    // Horizontal position = canvas centre + user offset, clamped by the
    // configured horizontal margin so text never leaves the safe area.
    let x = if margin_h * 2.0 >= canvas_w_f {
        canvas_w_f / 2.0
    } else {
        (canvas_w_f / 2.0 + position.offset_x).clamp(margin_h, canvas_w_f - margin_h)
    };

    for cue in cues {
        // Shift into clip-local time and skip cues outside the window.
        let start = cue.start - clip.start;
        let end = cue.end - clip.start;
        if end <= 0.0 || start >= clip.duration {
            continue;
        }
        let start = start.max(0.0);
        let end = end.min(clip.duration);
        if end - start < 0.05 {
            continue;
        }

        let count = cue.lines.len().max(1);
        for (index, line) in cue.lines.iter().enumerate() {
            let y = match position.anchor {
                Anchor::Top => (position.offset_y + style.margin_v + index as f64 * line_height)
                    .round()
                    .clamp(0.0, canvas_h_f),
                Anchor::Center => {
                    let block_top = canvas_h_f / 2.0 + position.offset_y
                        - ((count - 1) as f64 * line_height) / 2.0;
                    (block_top + index as f64 * line_height)
                        .round()
                        .clamp(0.0, canvas_h_f)
                }
                Anchor::Bottom => {
                    let base = canvas_h_f - style.margin_v + position.offset_y;
                    (base - ((count - 1 - index) as f64 * line_height))
                        .round()
                        .clamp(0.0, canvas_h_f)
                }
            };

            let tags = animation_tags(style.animation, alignment, x, y, font_size);
            let text = if style.highlight_enabled {
                karaoke_text(line, start, end, style.highlight_animation)
            } else {
                escape_text(line)
            };
            out.push_str(&format!(
                "Dialogue: 0,{},{},Default,,0,0,0,,{tags}{text}\n",
                ass_time(start),
                ass_time(end),
            ));
        }
    }

    out
}

fn sanitize_font(font: &str) -> String {
    let trimmed = font.trim();
    if trimmed.is_empty() {
        "Arial".to_string()
    } else {
        trimmed.replace(',', " ")
    }
}

fn escape_text(line: &str) -> String {
    line.replace('{', "(").replace('}', ")")
}

/// Karaoke version of one dialogue line: every word gets a `{\k…}` tag whose
/// duration is its share of the line window. Whisper only produces cue-level
/// timings, so the words are spread evenly across the cue — the same maths the
/// preview uses to light the words up live.
fn karaoke_text(line: &str, start: f64, end: f64, animation: HighlightAnimation) -> String {
    let words: Vec<&str> = line.split_whitespace().collect();
    if words.is_empty() {
        return escape_text(line);
    }
    let tag = animation.karaoke_tag();
    let centis = ((end - start).max(0.0) / words.len() as f64 * 100.0)
        .round()
        .max(1.0) as u64;

    let mut out = String::with_capacity(line.len() + words.len() * 14);
    for (index, word) in words.iter().enumerate() {
        if index > 0 {
            out.push(' ');
        }
        out.push_str(&format!("{{{tag}{centis}}}"));
        out.push_str(&escape_text(word));
    }
    out
}

/// Override tags for one dialogue line: anchor, position and entrance effect.
///
/// The timings mirror the CSS keyframes in `src/index.css`, so the live
/// preview and the burned-in clip animate identically.
fn animation_tags(
    animation: SubtitleAnimation,
    alignment: u8,
    x: f64,
    y: f64,
    font_size: f64,
) -> String {
    match animation {
        SubtitleAnimation::None => {
            format!("{{\\an{alignment}\\pos({x:.0},{y:.0})}}")
        }
        SubtitleAnimation::Fade => {
            format!("{{\\an{alignment}\\pos({x:.0},{y:.0})\\fad(450,0)}}")
        }
        SubtitleAnimation::SlideUp => {
            // Start 0.7 em below the final spot and slide up into place over 250 ms.
            let from = y + (font_size * 0.7).round();
            format!("{{\\an{alignment}\\move({x:.0},{from:.0},{x:.0},{y:.0},0,250)\\fad(150,0)}}")
        }
        SubtitleAnimation::SlideDown => {
            let from = y - (font_size * 0.7).round();
            format!("{{\\an{alignment}\\move({x:.0},{from:.0},{x:.0},{y:.0},0,250)\\fad(150,0)}}")
        }
        SubtitleAnimation::Pop => {
            // Scale from 55% to 100% over 400 ms with a small overshoot.
            format!(
                "{{\\an{alignment}\\pos({x:.0},{y:.0})\\fscx55\\fscy55\
                 \\t(0,300,\\fscx108\\fscy108)\\t(300,400,\\fscx100\\fscy100)\
                 \\fad(120,0)}}"
            )
        }
    }
}

/// `#RRGGBB` + alpha byte → `&HAABBGGRR&`.
fn ass_color(hex: &str, alpha: u8) -> String {
    let clean = hex.trim().trim_start_matches('#');
    let parsed = u32::from_str_radix(clean, 16).ok();
    let (r, g, b) = match parsed {
        Some(value) if clean.len() == 6 => (
            ((value >> 16) & 0xFF) as u8,
            ((value >> 8) & 0xFF) as u8,
            (value & 0xFF) as u8,
        ),
        _ => (255, 255, 255),
    };
    format!("&H{alpha:02X}{b:02X}{g:02X}{r:02X}&")
}

fn ass_time(seconds: f64) -> String {
    let total = seconds.max(0.0);
    let hours = (total / 3600.0).floor() as u64;
    let minutes = ((total % 3600.0) / 60.0).floor() as u64;
    let secs = (total % 60.0).floor() as u64;
    let centis = ((total - (hours as f64 * 3600.0 + minutes as f64 * 60.0 + secs as f64)) * 100.0)
        .round()
        .clamp(0.0, 99.0) as u64;
    format!("{hours}:{minutes:02}:{secs:02}.{centis:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRT: &str = "1\n00:00:01,000 --> 00:00:03,500\nHello world\n\n\
                       2\r\n00:00:31,000 --> 00:00:33,000\r\nSecond line\r\n";

    #[test]
    fn parses_srt_cues_and_timestamps() {
        let cues = parse_srt(SRT);
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].lines, vec!["Hello world".to_string()]);
        assert!((cues[0].start - 1.0).abs() < 1e-9);
        assert!((cues[0].end - 3.5).abs() < 1e-9);
        assert_eq!(cues[1].lines, vec!["Second line".to_string()]);
    }

    #[test]
    fn parses_srt_with_bom_and_numeric_dialogue_lines() {
        let bom_srt = "\u{feff}1\n00:00:00,500 --> 00:00:02,000\n2026\n\n2\n00:00:02,500 --> 00:00:04,000\n100\n";
        let cues = parse_srt(bom_srt);
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].lines, vec!["2026".to_string()]);
        assert_eq!(cues[1].lines, vec!["100".to_string()]);
    }

    #[test]
    fn whisper_cpp_command_uses_valid_flags_and_language() {
        let (engine, args_auto) = build_whisper_cpp_args(
            Path::new("speech.wav"),
            Path::new("transcript"),
            Path::new("ggml-base.bin"),
            None,
        );
        assert_eq!(engine, "whisper.cpp");
        assert!(!args_auto.contains(&"-r".to_string()));
        assert!(args_auto.contains(&"-pp".to_string()));
        assert!(args_auto.contains(&"-osrt".to_string()));
        assert!(args_auto.contains(&"-of".to_string()));
        assert!(args_auto.windows(2).any(|w| w == ["-l", "auto"]));

        let (_, args_ru) = build_whisper_cpp_args(
            Path::new("speech.wav"),
            Path::new("transcript"),
            Path::new("ggml-base.bin"),
            Some("ru"),
        );
        assert!(args_ru.windows(2).any(|w| w == ["-l", "ru"]));
    }

    #[test]
    fn ass_shifts_times_into_clip_local_time() {
        let cues = parse_srt(SRT);
        let clip = ClipPlan {
            index: 0,
            start: 30.0,
            duration: 10.0,
            end: 40.0,
        };
        let ass = cues_to_ass(
            &cues,
            &clip,
            &SubtitleStyle::default(),
            &SubtitlePosition::default(),
            1080,
            1920,
        );

        assert!(ass.contains("PlayResX: 1080"));
        assert!(ass.contains("PlayResY: 1920"));
        // The cue at 1s lies outside the 30–40s window and must be dropped.
        assert!(!ass.contains("Hello"));
        assert!(ass.contains("Second"));
        assert!(ass.contains("line"));
        // 31s − 30s start → 0:00:01.00
        assert!(ass.contains("0:00:01.00"));
        assert!(ass.contains("\\pos("));
        // Bottom anchor by default.
        assert!(ass.contains("\\an2"));
    }

    #[test]
    fn ass_colour_is_bgr_with_alpha() {
        assert_eq!(ass_color("#FF0000", 0), "&H000000FF&");
        assert_eq!(ass_color("112233", 0), "&H00332211&");
        // Fallback for garbage input keeps the pipeline alive.
        assert_eq!(ass_color("nope", 0), "&H00FFFFFF&");
    }

    #[test]
    fn multiline_cues_become_one_event_per_line() {
        let cues = vec![SubtitleCue {
            start: 0.0,
            end: 2.0,
            lines: vec!["first".into(), "second".into()],
        }];
        let clip = ClipPlan {
            index: 0,
            start: 0.0,
            duration: 5.0,
            end: 5.0,
        };
        let ass = cues_to_ass(
            &cues,
            &clip,
            &SubtitleStyle::default(),
            &SubtitlePosition {
                anchor: Anchor::Center,
                offset_x: 0.0,
                offset_y: 0.0,
            },
            1080,
            1920,
        );
        let dialogues = ass.matches("Dialogue:").count();
        assert_eq!(dialogues, 2);
        assert!(ass.contains("\\an5"));
    }

    #[test]
    fn entrance_animation_emits_matching_tags() {
        let cues = vec![SubtitleCue {
            start: 0.0,
            end: 2.0,
            lines: vec!["hello".into()],
        }];
        let clip = ClipPlan {
            index: 0,
            start: 0.0,
            duration: 5.0,
            end: 5.0,
        };

        let render = |animation: SubtitleAnimation| {
            let style = SubtitleStyle {
                animation,
                ..SubtitleStyle::default()
            };
            cues_to_ass(
                &cues,
                &clip,
                &style,
                &SubtitlePosition::default(),
                1080,
                1920,
            )
        };

        assert!(render(SubtitleAnimation::None).contains("\\pos("));
        assert!(render(SubtitleAnimation::Fade).contains("\\fad(450,0)"));
        let slide_up = render(SubtitleAnimation::SlideUp);
        assert!(slide_up.contains("\\move("));
        assert!(slide_up.contains(",0,250)"));
        let slide_down = render(SubtitleAnimation::SlideDown);
        assert!(slide_down.contains("\\move("));
        assert!(slide_down.contains(",0,250)"));
        let pop = render(SubtitleAnimation::Pop);
        assert!(pop.contains("\\fscx55\\fscy55"));
        assert!(pop.contains("\\t(0,300,\\fscx108\\fscy108)"));
        assert!(pop.contains("\\t(300,400,\\fscx100\\fscy100)"));
        // Unknown/missing JSON fields fall back to the default (no animation).
        let json = serde_json::from_str::<SubtitleStyle>("{}").unwrap();
        assert_eq!(json.animation, SubtitleAnimation::None);
    }

    #[test]
    fn style_and_position_reach_the_ass_header() {
        let style = SubtitleStyle {
            font_family: "Impact".into(),
            font_size: 72.0,
            bold: false,
            background_enabled: true,
            background_opacity: 0.5,
            ..SubtitleStyle::default()
        };
        let clip = ClipPlan {
            index: 1,
            start: 5.0,
            duration: 5.0,
            end: 10.0,
        };
        let ass = cues_to_ass(
            &parse_srt(SRT),
            &clip,
            &style,
            &SubtitlePosition::default(),
            1080,
            1920,
        );
        assert!(ass.contains("Style: Default,Impact,72,"));
        assert!(ass.contains(",3,"), "background box uses BorderStyle 3");
        assert!(ass.contains("&H80"), "50% opacity → alpha 0x80");
    }
}
