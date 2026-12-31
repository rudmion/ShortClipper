//! Video source handling: local file validation, URL download and live stream
//! capture. Everything is resolved to a local media file that the rest of the
//! pipeline can analyse.

use crate::config::AppConfig;
use crate::error::{AppError, AppResult};
use crate::media::analyze::{self, VideoInfo};
use crate::media::process;
use crate::media::progress;
use crate::media::tools;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tauri::AppHandle;

const ALLOWED_EXTENSIONS: &[&str] = &[
    "mp4", "mov", "mkv", "webm", "avi", "m4v", "flv", "wmv", "ts", "mts", "m2ts", "mpg", "mpeg",
    "3gp", "ogv",
];

const YT_DLP_ENVS: &[(&str, &str)] = &[("PYTHONUTF8", "1"), ("PYTHONIOENCODING", "utf-8")];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum SourceKind {
    File,
    Link,
    Stream,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceRequest {
    pub kind: SourceKind,
    pub path: Option<String>,
    pub url: Option<String>,
    /// How many seconds to grab from a live stream.
    pub capture_seconds: Option<f64>,
    /// Download height cap for the `Link` source; `None` = best available
    /// (often 4K — much slower and rarely needed for short clips).
    #[serde(default)]
    pub max_height: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceInfo {
    pub kind: SourceKind,
    /// File name shown in the UI.
    pub display_name: String,
    /// Absolute path of the local media file used for rendering.
    /// Empty for link sources until the on-demand download runs.
    pub local_path: String,
    /// Original location (path or URL) the file came from.
    pub origin: String,
    /// True when the file lives in the app cache and can be cleaned up.
    pub is_temp: bool,
    /// Direct stream URL the preview can play immediately — set for link
    /// sources before (and as a fallback after) the full download.
    pub stream_url: Option<String>,
}

/// What `resolve_source` hands back: the source descriptor plus analysed
/// metadata, so opening a link needs a single round trip and no ffprobe.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedSource {
    pub source: SourceInfo,
    pub video: VideoInfo,
}

/// Entry point used by the `resolve_source` command.
///
/// File and stream sources are resolved to a local file and analysed right
/// away. Links are only *read* (metadata + direct stream URLs, no download)
/// — the full file is fetched later, on demand, by `download_link`.
pub fn resolve(
    app: &AppHandle,
    request: &SourceRequest,
    work_dir: &Path,
    cfg: &AppConfig,
) -> AppResult<ResolvedSource> {
    match request.kind {
        SourceKind::File => {
            let raw = request
                .path
                .clone()
                .filter(|p| !p.trim().is_empty())
                .ok_or_else(|| AppError::invalid_input("Видеофайл не выбран."))?;
            let source = resolve_file(Path::new(&raw))?;
            let video = analyze::analyze(Path::new(&source.local_path), &cfg.tool_paths)?;
            Ok(ResolvedSource { source, video })
        }
        SourceKind::Link => {
            let url = request
                .url
                .clone()
                .filter(|u| !u.trim().is_empty())
                .ok_or_else(|| AppError::invalid_input("Сначала вставьте ссылку на видео."))?;
            extract_link(app, &url, request.max_height, cfg)
        }
        SourceKind::Stream => {
            let url = request
                .url
                .clone()
                .filter(|u| !u.trim().is_empty())
                .ok_or_else(|| AppError::invalid_input("Сначала укажите URL трансляции."))?;
            let seconds = request.capture_seconds.unwrap_or(30.0).clamp(1.0, 3600.0);
            let source = capture_stream(app, &url, seconds, work_dir, cfg)?;
            let video = analyze::analyze(Path::new(&source.local_path), &cfg.tool_paths)?;
            Ok(ResolvedSource { source, video })
        }
    }
}

fn validate_url(url: &str) -> AppResult<String> {
    let trimmed = url.trim();
    if !(trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("rtmp://")
        || trimmed.starts_with("rtsp://")
        || trimmed.starts_with("mms://"))
    {
        return Err(AppError::invalid_input(
            "Поддерживаются только URL http(s), rtmp и rtsp.",
        )
        .with_hint("Пример: https://www.youtube.com/watch?v=…"));
    }
    Ok(trimmed.to_string())
}

fn yt_dlp_command(yt_dlp: &Path) -> std::process::Command {
    let mut cmd = tools::command(yt_dlp);
    for (k, v) in YT_DLP_ENVS {
        cmd.env(k, v);
    }
    cmd
}

/// Only pass browser cookies / cookies.txt when the user explicitly configured
/// them. Auto-probing Chrome/Edge profiles on Windows fails under DPAPI app-bound
/// encryption (Chrome 127+) and locked SQLite DBs even for public videos.
fn yt_dlp_auth_args(cfg: &AppConfig) -> Vec<String> {
    if let Some(browser) = cfg
        .yt_dlp_browser
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return vec!["--cookies-from-browser".to_string(), browser.to_string()];
    }

    if let Some(path) = cfg
        .yt_dlp_cookies
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return vec!["--cookies".to_string(), path.to_string()];
    }

    Vec::new()
}

fn append_yt_dlp_runtime_args(args: &mut Vec<String>, cfg: &AppConfig) {
    args.extend(yt_dlp_auth_args(cfg));
    if let Some(deno) = tools::resolve(None, &["deno"]) {
        args.push("--js-runtimes".to_string());
        args.push(format!("deno:{}", deno.display()));
    }
}

fn append_ffmpeg_location_arg(args: &mut Vec<String>, cfg: &AppConfig) {
    if let Ok(ffmpeg) = tools::ffmpeg(&cfg.tool_paths) {
        args.push("--ffmpeg-location".to_string());
        args.push(ffmpeg.display().to_string());
    }
}

/// Reads a link's metadata with yt-dlp **without downloading any video
/// bytes**: `-J` dumps one JSON document to stdout (a couple of seconds),
/// carrying duration/resolution and the direct stream URLs the preview
/// plays instantly. The full file is fetched later by `download_link`.
fn extract_link(
    app: &AppHandle,
    url: &str,
    max_height: Option<u32>,
    cfg: &AppConfig,
) -> AppResult<ResolvedSource> {
    let url = validate_url(url)?;
    let yt_dlp = tools::yt_dlp(&cfg.tool_paths)?;

    progress::emit(app, "preparing", 40.0, "Читаем информацию по ссылке…");

    let selector = format_selector(max_height);
    let mut args = vec![
        "--no-playlist".to_string(),
        "--no-warnings".to_string(),
        "-J".to_string(),
        "-f".to_string(),
        selector,
    ];
    append_yt_dlp_runtime_args(&mut args, cfg);
    args.push(url.clone());

    let output = yt_dlp_command(&yt_dlp)
        .args(&args)
        .output()
        .map_err(|err| {
            AppError::new(
                "process_failed",
                format!("Не удалось запустить yt-dlp: {err}"),
            )
        })?;

    if !output.status.success() {
        return Err(AppError::from_process(
            "yt-dlp",
            &String::from_utf8_lossy(&output.stderr),
            &String::from_utf8_lossy(&output.stdout),
        )
        .with_hint("Убедитесь, что ссылка открыта и не требует входа в аккаунт."));
    }

    let info: serde_json::Value = serde_json::from_slice(&output.stdout).map_err(|err| {
        AppError::new(
            "invalid_source",
            format!("yt-dlp вернул неожиданный ответ: {err}"),
        )
        .with_hint("Обновите yt-dlp или попробуйте другую ссылку.")
    })?;

    let source = SourceInfo {
        kind: SourceKind::Link,
        display_name: info
            .get("title")
            .and_then(|v| v.as_str())
            .filter(|t| !t.is_empty())
            .unwrap_or("видео по ссылке")
            .to_string(),
        // Nothing on disk yet — the preview streams `stream_url` and the
        // full file is only fetched when the user renders.
        local_path: String::new(),
        origin: url,
        is_temp: false,
        stream_url: preview_url(&info),
    };
    let video = video_from_info(&info)?;

    progress::emit(app, "preparing", 100.0, "Информация получена");
    Ok(ResolvedSource { source, video })
}

/// `VideoInfo` straight from yt-dlp's JSON — no ffprobe, because there is
/// no local file to probe yet.
fn video_from_info(info: &serde_json::Value) -> AppResult<VideoInfo> {
    let duration = info
        .get("duration")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    if duration <= 0.0 {
        return Err(AppError::new(
            "invalid_source",
            "Не удалось определить длительность видео по ссылке.",
        )
        .with_hint("Возможно, ссылка ведёт на трансляцию или неподдерживаемый ресурс."));
    }

    let req_video = info
        .get("requested_formats")
        .and_then(|v| v.as_array())
        .and_then(|list| list.iter().find(|f| codec_on(f, "vcodec")));

    let width = info
        .get("width")
        .and_then(|v| v.as_u64())
        .filter(|w| *w > 0)
        .or_else(|| req_video.and_then(|f| f.get("width").and_then(|v| v.as_u64())))
        .unwrap_or(0) as u32;
    let height = info
        .get("height")
        .and_then(|v| v.as_u64())
        .filter(|h| *h > 0)
        .or_else(|| req_video.and_then(|f| f.get("height").and_then(|v| v.as_u64())))
        .unwrap_or(0) as u32;
    let fps = info
        .get("fps")
        .and_then(|v| v.as_f64())
        .filter(|f| *f > 0.0)
        .or_else(|| {
            req_video.and_then(|f| f.get("fps").and_then(|v| v.as_f64()).filter(|v| *v > 0.0))
        })
        .unwrap_or(30.0);

    let video_codec = info
        .get("vcodec")
        .and_then(|v| v.as_str())
        .filter(|c| *c != "none" && !c.is_empty())
        .or_else(|| {
            req_video.and_then(|f| {
                f.get("vcodec")
                    .and_then(|v| v.as_str())
                    .filter(|c| *c != "none" && !c.is_empty())
            })
        })
        .map(short_codec)
        .unwrap_or_else(|| "неизвестно".to_string());
    let audio_codec = audio_codec_of(info).map(|c| short_codec(&c));

    let size_bytes = info
        .get("filesize")
        .or_else(|| info.get("filesize_approx"))
        .and_then(|v| v.as_u64())
        .filter(|s| *s > 0)
        .or_else(|| {
            let list = info.get("requested_formats")?.as_array()?;
            let sum: u64 = list
                .iter()
                .filter_map(|f| {
                    f.get("filesize")
                        .or_else(|| f.get("filesize_approx"))
                        .and_then(|v| v.as_u64())
                })
                .sum();
            (sum > 0).then_some(sum)
        })
        .unwrap_or(0);

    let title = info
        .get("title")
        .and_then(|v| v.as_str())
        .unwrap_or("видео");

    Ok(VideoInfo {
        path: String::new(),
        display_name: title.to_string(),
        duration,
        width,
        height,
        fps,
        has_audio: has_audio_stream(info),
        video_codec,
        audio_codec,
        size_bytes,
        frame_count: (duration * fps).round() as u64,
    })
}

/// Whether the selected download carries an audio track: a merged
/// `requested_formats` list is the most precise source, then the top-level
/// `acodec`, then any listed format.
fn has_audio_stream(info: &serde_json::Value) -> bool {
    if let Some(list) = info.get("requested_formats").and_then(|v| v.as_array()) {
        return list.iter().any(|f| codec_on(f, "acodec"));
    }
    if let Some(top) = info.get("acodec").and_then(|v| v.as_str()) {
        if top != "none" && !top.is_empty() {
            return true;
        }
    }
    info.get("formats")
        .and_then(|v| v.as_array())
        .is_some_and(|list| list.iter().any(|f| codec_on(f, "acodec")))
}

/// Audio codec of the download, preferring the merged selection.
fn audio_codec_of(info: &serde_json::Value) -> Option<String> {
    if let Some(list) = info.get("requested_formats").and_then(|v| v.as_array()) {
        if let Some(codec) = list
            .iter()
            .find(|f| codec_on(f, "acodec"))
            .and_then(|f| f.get("acodec").and_then(|v| v.as_str()))
        {
            return Some(codec.to_string());
        }
    }
    info.get("acodec")
        .and_then(|v| v.as_str())
        .filter(|c| *c != "none" && !c.is_empty())
        .map(str::to_string)
}

/// Is the given codec key present and active on this format entry?
fn codec_on(format: &serde_json::Value, key: &str) -> bool {
    format
        .get(key)
        .and_then(|v| v.as_str())
        .is_some_and(|c| c != "none" && !c.is_empty())
}

/// Best directly playable URL for the `<video>` preview: a combined
/// video+audio stream over plain HTTP(S), preferring H.264/MP4 so WebView2
/// plays reliably without AV1 decode issues. Falls back to a silent
/// video-only stream when no combined format exists.
fn preview_url(info: &serde_json::Value) -> Option<String> {
    let formats = info.get("formats")?.as_array()?;
    let height_of = |f: &serde_json::Value| {
        f.get("height").and_then(|v| v.as_u64()).unwrap_or(0)
    };
    let is_h264 = |f: &serde_json::Value| {
        f.get("vcodec")
            .and_then(|v| v.as_str())
            .is_some_and(|c| c.starts_with("avc1") || c.starts_with("avc3"))
    };

    let pick = |combined: bool| -> Option<serde_json::Value> {
        formats
            .iter()
            .filter(|f| {
                let url = f.get("url").and_then(|v| v.as_str()).unwrap_or("");
                let proto = f.get("protocol").and_then(|v| v.as_str()).unwrap_or("");
                let direct = !url.is_empty() && (proto == "http" || proto == "https");
                direct && codec_on(f, "vcodec") && codec_on(f, "acodec") == combined
            })
            .max_by_key(|f| {
                (
                    is_h264(f),
                    f.get("ext").and_then(|v| v.as_str()) == Some("mp4"),
                    height_of(f),
                )
            })
            .cloned()
    };

    pick(true)
        .or_else(|| pick(false))
        .and_then(|f| f.get("url").and_then(|v| v.as_str()).map(str::to_string))
}

/// yt-dlp reports full codec strings (`avc1.64001f`, `mp4a.40.2`); the UI
/// shows the short names ffprobe would give.
fn short_codec(codec: &str) -> String {
    let base = codec.split('.').next().unwrap_or(codec);
    match base {
        "avc1" | "avc3" => "h264".to_string(),
        "av01" => "av1".to_string(),
        "vp09" => "vp9".to_string(),
        "hvc1" | "hev1" => "hevc".to_string(),
        "mp4a" => "aac".to_string(),
        other => other.to_string(),
    }
}

pub fn resolve_file(path: &Path) -> AppResult<SourceInfo> {
    if !path.is_file() {
        return Err(AppError::new(
            "invalid_source",
            format!("Файл не найден: {}", path.display()),
        )
        .with_hint("Выберите видеофайл заново."));
    }

    let extension = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    if !ALLOWED_EXTENSIONS.contains(&extension.as_str()) {
        return Err(AppError::new(
            "unsupported_format",
            format!("Формат `.{extension}` не поддерживается."),
        )
        .with_hint(format!(
            "Поддерживаются: {}.",
            ALLOWED_EXTENSIONS.join(", ")
        )));
    }

    let display_name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "видео".to_string());

    Ok(SourceInfo {
        kind: SourceKind::File,
        display_name,
        local_path: path.display().to_string(),
        origin: path.display().to_string(),
        is_temp: false,
        stream_url: None,
    })
}

/// Downloads a link with yt-dlp, forwarding download percentage as progress.
pub fn download_link(
    app: &AppHandle,
    url: &str,
    max_height: Option<u32>,
    work_dir: &Path,
    cfg: &AppConfig,
) -> AppResult<SourceInfo> {
    let url = validate_url(url)?;
    let yt_dlp = tools::yt_dlp(&cfg.tool_paths)?;

    std::fs::create_dir_all(work_dir)?;
    // Start from a clean cache: `last_existing_file` must never be able to
    // pick a video downloaded for a previous link.
    clear_download_cache(work_dir);

    // Pure ASCII template prevents Windows MAX_PATH / forbidden-character /
    // locale encoding issues on Cyrillic or emoji video titles.
    let output_template = work_dir
        .join("source-%(id)s.%(ext)s")
        .display()
        .to_string();

    // `--print-to-file` (unlike `--print`) does NOT imply --quiet, so the
    // full `[download] Destination:` / `[Merger]` stream log stays on stdout
    // and the final path lands in this file instead of the log noise.
    let path_file = work_dir.join("download-path.txt");
    // The command *appends* — drop any leftover from a previous run.
    let _ = std::fs::remove_file(&path_file);

    let selector = format_selector(max_height);
    // Fallback estimate: a `+` in the selector means two streams (video and
    // audio). Refined by yt-dlp's own `[info] … Downloading N format(s)` line.
    let mut expected_stages = selector.matches('+').count().max(1);

    let mut args = vec![
        "--no-playlist".to_string(),
        "--newline".to_string(),
        "--no-part".to_string(),
        "--no-warnings".to_string(),
        // Fragments of one format are fetched in parallel — the single biggest
        // speed-up for HLS/DASH sources.
        "--concurrent-fragments".to_string(),
        "4".to_string(),
        "-f".to_string(),
        selector,
        "--merge-output-format".to_string(),
        "mp4".to_string(),
        "-o".to_string(),
        output_template,
        "--print-to-file".to_string(),
        "after_move:filepath".to_string(),
        path_file.display().to_string(),
    ];
    append_ffmpeg_location_arg(&mut args, cfg);
    append_yt_dlp_runtime_args(&mut args, cfg);
    args.push(url.clone());

    progress::emit(app, "downloading", 0.0, "Начинается загрузка…");

    // One `Destination:` line per stream (video, then audio); each stream
    // reports its own 0→100% run.
    let mut streams_started = 0usize;
    let mut max_overall = 0.0f64;
    let mut merging = false;

    let result = process::spawn_streaming_with_env(&yt_dlp, &args, YT_DLP_ENVS, &mut |line| {
        if line.starts_with("[download] Destination:") {
            streams_started += 1;
            return;
        }

        if line.starts_with("[info]") {
            // `[info] ID: Downloading 1 format(s): 395+251` — a `+` between
            // format ids means the streams are downloaded separately.
            if let Some(ids) = line.split("format(s):").nth(1) {
                expected_stages = if ids.contains('+') { 2 } else { 1 };
            }
            return;
        }

        if !merging && (line.starts_with("[Merger]") || line.contains("Merging")) {
            merging = true;
            progress::emit(app, "downloading", 99.0, "Склейка видео и аудио…");
            return;
        }

        if let Some(percent) = parse_download_percent(line) {
            // Fold the per-stream runs into one monotonic counter so the bar
            // never jumps backwards when the second stream starts at 0%.
            let current = streams_started.saturating_sub(1);
            let stages = expected_stages.max(streams_started).max(1) as f64;
            let overall = ((current as f64 * 100.0 + percent) / stages).clamp(0.0, 99.0);
            max_overall = max_overall.max(overall);

            let label = if current == 0 {
                "Загрузка видео"
            } else {
                "Загрузка звука"
            };
            progress::emit(
                app,
                "downloading",
                max_overall as f32,
                format!("{label} {percent:.0}%"),
            );
        }
    });

    let streamed = result.map_err(|err| {
        AppError::new(
            "download_failed",
            format!("Не удалось запустить yt-dlp: {}", err.message),
        )
        .with_hint("Установите yt-dlp или укажите его путь в разделе Настройки → Инструменты.")
    })?;

    if !streamed.status.success() {
        return Err(AppError::from_process("yt-dlp", &streamed.stderr, "").with_hint(
            "Убедитесь, что ссылка доступна и не является приватной или с возрастным ограничением.",
        ));
    }

    progress::emit(app, "downloading", 100.0, "Загрузка завершена");

    // The final path was written by `--print-to-file after_move:filepath`.
    let printed_path = std::fs::read_to_string(&path_file)
        .ok()
        .map(|text| PathBuf::from(text.trim()))
        .filter(|path| path.is_file());
    let path = printed_path
        .or_else(|| find_downloaded_file(&streamed.stderr))
        .or_else(|| last_existing_file(work_dir))
        .ok_or_else(|| {
            AppError::new(
                "download_failed",
                "yt-dlp завершил работу, но видеофайл не найден в папке кэша.",
            )
            .with_hint("Попробуйте другую ссылку или проверьте подключение к интернету.")
        })?;

    let display_name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "скачанное видео".to_string());

    Ok(SourceInfo {
        kind: SourceKind::Link,
        display_name,
        local_path: path.display().to_string(),
        origin: url,
        is_temp: true,
        stream_url: None,
    })
}

/// Prefer H.264 (`avc1`) + AAC (`mp4a`) first with clean fallbacks so renders
/// and previews avoid slow software AV1 decoding.
fn format_selector(max_height: Option<u32>) -> String {
    match max_height {
        Some(height) => format!(
            "bv*[height<={height}][vcodec^=avc1]+ba[acodec^=mp4a]/\
             bv*[height<={height}][vcodec^=avc1]+ba/\
             bv*[height<={height}]+ba/\
             b[height<={height}]/b"
        ),
        None => {
            "bv*[vcodec^=avc1]+ba[acodec^=mp4a]/bv*[vcodec^=avc1]+ba/bv*+ba/b".to_string()
        }
    }
}

/// Removes files from the download cache, keeping subdirectories
/// (`work/subtitles`, `work/render`) intact.
fn clear_download_cache(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Downloads just the audio track of a link — an order of magnitude smaller
/// than the video — so whisper can transcribe while the full file is still
/// only a preview stream.
pub fn fetch_audio(
    app: &AppHandle,
    url: &str,
    work_dir: &Path,
    cfg: &AppConfig,
) -> AppResult<PathBuf> {
    let url = validate_url(url)?;
    let yt_dlp = tools::yt_dlp(&cfg.tool_paths)?;
    std::fs::create_dir_all(work_dir)?;

    // yt-dlp skips files that already exist — stale audio from a previous
    // video must go first.
    if let Ok(entries) = std::fs::read_dir(work_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let is_old_audio = path.is_file()
                && path
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with("audio."));
            if is_old_audio {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    let template = work_dir.join("audio.%(ext)s").display().to_string();
    let mut args = vec![
        "--no-playlist".to_string(),
        "--newline".to_string(),
        "--no-part".to_string(),
        "--no-warnings".to_string(),
        "--concurrent-fragments".to_string(),
        "4".to_string(),
        // Best audio only — video streams are never touched.
        "-f".to_string(),
        "ba/b".to_string(),
        "-o".to_string(),
        template,
    ];
    append_ffmpeg_location_arg(&mut args, cfg);
    append_yt_dlp_runtime_args(&mut args, cfg);
    args.push(url.clone());

    progress::emit(app, "downloading", 0.0, "Скачиваем аудио…");
    let mut max_percent = 0.0f64;
    let result = process::spawn_streaming_with_env(&yt_dlp, &args, YT_DLP_ENVS, &mut |line| {
        if let Some(percent) = parse_download_percent(line) {
            max_percent = max_percent.max(percent);
            progress::emit(
                app,
                "downloading",
                max_percent.clamp(0.0, 99.0) as f32,
                format!("Аудио {percent:.0}%"),
            );
        }
    })?;

    if !result.status.success() {
        return Err(AppError::from_process("yt-dlp", &result.stderr, "")
            .with_hint("Не удалось скачать аудио — проверьте ссылку и подключение к интернету."));
    }

    let audio = std::fs::read_dir(work_dir)?
        .flatten()
        .map(|entry| entry.path())
        .find(|path| {
            path.is_file()
                && path
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with("audio."))
        })
        .ok_or_else(|| {
            AppError::new(
                "download_failed",
                "Аудио-дорожка не найдена после скачивания.",
            )
            .with_hint("Попробуйте запустить генерацию субтитров ещё раз.")
        })?;

    progress::emit(app, "downloading", 100.0, "Аудио готово");
    Ok(audio)
}

fn parse_download_percent(line: &str) -> Option<f64> {
    let idx = line.find("[download]")?;
    let rest = &line[idx + "[download]".len()..];
    let token = rest.split_whitespace().next()?;
    token.strip_suffix('%')?.trim().parse::<f64>().ok()
}

fn find_downloaded_file(text: &str) -> Option<PathBuf> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(PathBuf::from)
        .filter(|path| path.is_file() && is_media_file(path))
        .next_back()
}

fn last_existing_file(dir: &Path) -> Option<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && is_media_file(p))
        .collect();
    files.sort();
    files.pop()
}

/// Whether the path looks like a video yt-dlp could have produced — keeps
/// helper files in the cache (e.g. `download-path.txt`) out of the fallbacks.
fn is_media_file(path: &Path) -> bool {
    path.extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .is_some_and(|ext| ALLOWED_EXTENSIONS.contains(&ext.as_str()))
}

struct StreamInput {
    url: String,
    headers: Option<String>,
}

fn is_direct_stream_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    if !(lower.starts_with("http://") || lower.starts_with("https://")) {
        return true;
    }
    let without_query = lower.split(&['?', '#'][..]).next().unwrap_or(&lower);
    [".m3u8", ".mpd", ".flv", ".ts", ".mp4", ".mkv", ".webm"]
        .iter()
        .any(|ext| without_query.ends_with(ext))
}

fn format_headers(
    item: &serde_json::Value,
    root: &serde_json::Value,
) -> Option<String> {
    let map = item
        .get("http_headers")
        .or_else(|| root.get("http_headers"))
        .and_then(|v| v.as_object())?;
    if map.is_empty() {
        return None;
    }
    let mut out = String::new();
    for (k, v) in map {
        if let Some(val) = v.as_str() {
            out.push_str(&format!("{k}: {val}\r\n"));
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Attempts to resolve YouTube Live / Twitch / Kick page URLs to direct media
/// URLs using yt-dlp. Returns `None` if yt-dlp is unavailable or cannot parse
/// the URL, so `capture_stream` can fall back to passing the URL to ffmpeg.
fn resolve_stream_inputs(url: &str, cfg: &AppConfig) -> Option<(StreamInput, Option<StreamInput>)> {
    let yt_dlp = tools::yt_dlp(&cfg.tool_paths).ok()?;
    let mut args = vec![
        "--no-playlist".to_string(),
        "--no-warnings".to_string(),
        "-J".to_string(),
        "-f".to_string(),
        "best[height<=720][vcodec!=none][acodec!=none]/bestvideo[height<=720]+bestaudio/best[height<=720]/best".to_string(),
    ];
    append_yt_dlp_runtime_args(&mut args, cfg);
    args.push(url.to_string());

    let output = yt_dlp_command(&yt_dlp).args(&args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let info: serde_json::Value = serde_json::from_slice(&output.stdout).ok()?;

    if let Some(req) = info.get("requested_formats").and_then(|v| v.as_array()) {
        let video_item = req.iter().find(|f| codec_on(f, "vcodec"))?;
        let video_url = video_item.get("url").and_then(|v| v.as_str())?;
        let video_input = StreamInput {
            url: video_url.to_string(),
            headers: format_headers(video_item, &info),
        };
        let audio_input = req
            .iter()
            .find(|f| !codec_on(f, "vcodec") && codec_on(f, "acodec"))
            .and_then(|a| {
                let a_url = a.get("url").and_then(|v| v.as_str())?;
                Some(StreamInput {
                    url: a_url.to_string(),
                    headers: format_headers(a, &info),
                })
            });
        return Some((video_input, audio_input));
    }

    let direct_url = info.get("url").and_then(|v| v.as_str())?;
    Some((
        StreamInput {
            url: direct_url.to_string(),
            headers: format_headers(&info, &info),
        },
        None,
    ))
}

fn push_stream_input_args(args: &mut Vec<String>, input: &StreamInput) {
    let lower = input.url.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        args.extend([
            "-reconnect".to_string(),
            "1".to_string(),
            "-reconnect_streamed".to_string(),
            "1".to_string(),
            "-reconnect_delay_max".to_string(),
            "5".to_string(),
            "-rw_timeout".to_string(),
            "30000000".to_string(),
        ]);
        if let Some(headers) = &input.headers {
            args.push("-headers".to_string());
            args.push(headers.clone());
        }
    }
    args.push("-i".to_string());
    args.push(input.url.clone());
}

fn build_capture_args(
    primary: &StreamInput,
    audio: Option<&StreamInput>,
    seconds: f64,
    out_path: &Path,
    reencode: bool,
) -> Vec<String> {
    let mut args = vec![
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-y".to_string(),
    ];
    push_stream_input_args(&mut args, primary);
    if let Some(audio_in) = audio {
        push_stream_input_args(&mut args, audio_in);
    }

    args.extend(["-t".to_string(), format!("{seconds:.2}")]);

    if audio.is_some() {
        args.extend([
            "-map".to_string(),
            "0:v:0".to_string(),
            "-map".to_string(),
            "1:a:0".to_string(),
        ]);
    }

    if reencode {
        args.extend([
            "-c:v".to_string(),
            "libx264".to_string(),
            "-preset".to_string(),
            "veryfast".to_string(),
            "-c:a".to_string(),
            "aac".to_string(),
        ]);
    } else {
        args.extend(["-c".to_string(), "copy".to_string()]);
    }

    args.extend(["-f".to_string(), "mp4".to_string()]);
    if !reencode {
        args.extend(["-progress".to_string(), "pipe:1".to_string(), "-nostats".to_string()]);
    }
    args.push(out_path.display().to_string());
    args
}

/// Captures a slice of a live stream to a local file with ffmpeg.
/// For web stream pages (YouTube Live, Twitch, Kick, etc.), resolves direct
/// stream URLs via `yt-dlp` first and falls back to passing the URL directly.
pub fn capture_stream(
    app: &AppHandle,
    url: &str,
    seconds: f64,
    work_dir: &Path,
    cfg: &AppConfig,
) -> AppResult<SourceInfo> {
    let url = validate_url(url)?;
    let ffmpeg = tools::ffmpeg(&cfg.tool_paths)?;

    std::fs::create_dir_all(work_dir)?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let out_path = work_dir.join(format!("capture-{stamp}.mp4"));

    progress::emit(app, "capturing", 0.0, "Подключение к трансляции…");

    let (primary, secondary) = if is_direct_stream_url(&url) {
        (
            StreamInput {
                url: url.clone(),
                headers: None,
            },
            None,
        )
    } else {
        resolve_stream_inputs(&url, cfg).unwrap_or((
            StreamInput {
                url: url.clone(),
                headers: None,
            },
            None,
        ))
    };

    let args = build_capture_args(&primary, secondary.as_ref(), seconds, &out_path, false);

    let mut last_percent = -1.0f32;
    let result = process::spawn_streaming(&ffmpeg, &args, &mut |line| {
        if let Some(done) = process::out_time_seconds(line) {
            let percent = ((done / seconds) * 100.0).clamp(0.0, 100.0) as f32;
            if (percent - last_percent).abs() >= 1.0 {
                last_percent = percent;
                progress::emit(
                    app,
                    "capturing",
                    percent,
                    format!("Захват трансляции {percent:.0}%"),
                );
            }
        }
    })?;

    if !result.status.success() {
        // Live sources often refuse `-c copy` into mp4 — retry re-encoding.
        let _ = std::fs::remove_file(&out_path);
        let fallback_args =
            build_capture_args(&primary, secondary.as_ref(), seconds, &out_path, true);
        let fallback = tools::command(&ffmpeg).args(&fallback_args).output()?;
        if !fallback.status.success() {
            return Err(AppError::from_process(
                "ffmpeg",
                &String::from_utf8_lossy(&fallback.stderr),
                "",
            )
            .with_hint("Сначала проверьте, открывается ли URL трансляции в браузере или VLC."));
        }
    }

    if !out_path.is_file() {
        return Err(AppError::new(
            "capture_failed",
            "Захват трансляции не создал файл.",
        ));
    }

    progress::emit(app, "capturing", 100.0, "Трансляция захвачена");

    Ok(SourceInfo {
        kind: SourceKind::Stream,
        display_name: format!("stream-capture-{stamp}.mp4"),
        local_path: out_path.display().to_string(),
        origin: url,
        is_temp: true,
        stream_url: None,
    })
}

/// Convenience for callers that only need a quiet child process.
#[allow(dead_code)]
pub fn run_quiet(bin: &Path, args: &[String]) -> AppResult<std::process::ExitStatus> {
    let status = tools::command(bin)
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .status()?;
    Ok(status)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_info() -> serde_json::Value {
        serde_json::json!({
            "title": "Test video",
            "duration": 12.5,
            "fps": 30.0,
            "width": 1920,
            "height": 1080,
            "vcodec": "avc1.640028",
            "acodec": "none",
            "filesize_approx": 12345,
            "requested_formats": [
                {"format_id": "137", "vcodec": "avc1.640028", "acodec": "none", "width": 1920, "height": 1080},
                {"format_id": "140", "vcodec": "none", "acodec": "mp4a.40.2"}
            ],
            "formats": [
                {"format_id": "18", "url": "https://a/18.mp4", "protocol": "https",
                 "vcodec": "avc1.42001E", "acodec": "mp4a.40.2", "height": 360, "ext": "mp4"},
                {"format_id": "137", "url": "https://a/137.mp4", "protocol": "https",
                 "vcodec": "avc1.640028", "acodec": "none", "height": 1080, "ext": "mp4"},
                {"format_id": "96", "url": "https://a/96.m3u8", "protocol": "m3u8_native",
                 "vcodec": "avc1.640028", "acodec": "mp4a.40.2", "height": 1080, "ext": "mp4"},
                {"format_id": "251", "url": "https://a/251.webm", "protocol": "https",
                 "vcodec": "none", "acodec": "opus", "height": null, "ext": "webm"}
            ]
        })
    }

    #[test]
    fn extraction_metadata_is_parsed_without_downloading() {
        let video = video_from_info(&sample_info()).expect("parseable metadata");
        assert_eq!(video.duration, 12.5);
        assert_eq!((video.width, video.height), (1920, 1080));
        assert!(video.has_audio);
        assert_eq!(video.video_codec, "h264");
        assert_eq!(video.audio_codec.as_deref(), Some("aac"));
        assert_eq!(video.size_bytes, 12345);
        assert_eq!(video.frame_count, 375);
        assert_eq!(video.path, "");
    }

    #[test]
    fn video_from_info_falls_back_to_requested_formats() {
        let info = serde_json::json!({
            "title": "Split format",
            "duration": 20.0,
            "requested_formats": [
                {"vcodec": "avc1.640028", "acodec": "none", "width": 1280, "height": 720, "fps": 60.0, "filesize": 4000},
                {"vcodec": "none", "acodec": "mp4a.40.2", "filesize_approx": 1000}
            ]
        });
        let video = video_from_info(&info).expect("metadata from requested_formats");
        assert_eq!((video.width, video.height), (1280, 720));
        assert_eq!(video.fps, 60.0);
        assert_eq!(video.video_codec, "h264");
        assert_eq!(video.audio_codec.as_deref(), Some("aac"));
        assert_eq!(video.size_bytes, 5000);
    }

    #[test]
    fn preview_prefers_combined_direct_stream_over_hls() {
        // Combined https format wins; the m3u8 manifest is unplayable.
        let url = preview_url(&sample_info()).expect("a playable url");
        assert_eq!(url, "https://a/18.mp4");
    }

    #[test]
    fn preview_prefers_h264_mp4_for_webview() {
        let info = serde_json::json!({
            "formats": [
                {"url": "https://a/vp9.webm", "protocol": "https",
                 "vcodec": "vp09.00.31.08", "acodec": "opus", "height": 720, "ext": "webm"},
                {"url": "https://a/h264.mp4", "protocol": "https",
                 "vcodec": "avc1.42001E", "acodec": "mp4a.40.2", "height": 360, "ext": "mp4"}
            ]
        });
        assert_eq!(preview_url(&info).as_deref(), Some("https://a/h264.mp4"));
    }

    #[test]
    fn preview_falls_back_to_silent_video_when_no_combined_format() {
        let info = serde_json::json!({
            "formats": [
                {"url": "https://a/v.mp4", "protocol": "https",
                 "vcodec": "avc1", "acodec": "none", "height": 720}
            ]
        });
        assert_eq!(preview_url(&info).as_deref(), Some("https://a/v.mp4"));
    }

    #[test]
    fn video_without_audio_reports_no_audio() {
        let mut info = sample_info();
        info["requested_formats"] =
            serde_json::json!([{"vcodec": "avc1", "acodec": "none"}]);
        info["acodec"] = serde_json::json!("none");
        info["formats"] = serde_json::json!([
            {"url": "https://a/v.mp4", "protocol": "https",
             "vcodec": "avc1", "acodec": "none", "height": 720}
        ]);
        let video = video_from_info(&info).expect("parseable metadata");
        assert!(!video.has_audio);
        assert_eq!(video.audio_codec, None);
    }

    #[test]
    fn missing_duration_is_a_typed_error() {
        let info = serde_json::json!({"title": "live?", "formats": []});
        let err = video_from_info(&info).expect_err("duration is required");
        assert_eq!(err.code, "invalid_source");
    }

    #[test]
    fn auth_args_only_emit_when_explicitly_configured() {
        let empty = AppConfig::default();
        assert!(yt_dlp_auth_args(&empty).is_empty());

        let with_browser = AppConfig {
            yt_dlp_browser: Some("firefox".into()),
            ..AppConfig::default()
        };
        assert_eq!(
            yt_dlp_auth_args(&with_browser),
            vec!["--cookies-from-browser", "firefox"]
        );

        let with_cookies = AppConfig {
            yt_dlp_cookies: Some("C:\\cookies.txt".into()),
            ..AppConfig::default()
        };
        assert_eq!(
            yt_dlp_auth_args(&with_cookies),
            vec!["--cookies", "C:\\cookies.txt"]
        );
    }

    #[test]
    fn direct_stream_url_detection_handles_pages_and_manifests() {
        assert!(is_direct_stream_url("rtmp://live.example.com/app/key"));
        assert!(is_direct_stream_url("https://cdn.example.com/live/index.m3u8?token=abc"));
        assert!(!is_direct_stream_url("https://www.youtube.com/watch?v=live123"));
        assert!(!is_direct_stream_url("https://www.twitch.tv/somechannel"));
    }
}
