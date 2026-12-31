//! Video inspection through `ffprobe` (with an `ffmpeg -i` fallback when
//! `ffprobe` is absent, e.g. when using Python's `imageio-ffmpeg` bundle).

use crate::config::ToolPaths;
use crate::error::{AppError, AppResult};
use crate::media::tools;
use serde::Serialize;
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VideoInfo {
    pub path: String,
    pub display_name: String,
    /// Seconds.
    pub duration: f64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub has_audio: bool,
    pub video_codec: String,
    pub audio_codec: Option<String>,
    pub size_bytes: u64,
    /// Estimated total frames (`duration * fps`), used for progress math.
    pub frame_count: u64,
}

pub fn analyze(path: &Path, paths: &ToolPaths) -> AppResult<VideoInfo> {
    if !path.is_file() {
        return Err(AppError::new(
            "invalid_source",
            format!("Файл не найден: {}", path.display()),
        )
        .with_hint("Выберите существующий видеофайл."));
    }

    match tools::ffprobe(paths) {
        Ok(ffprobe) => analyze_with_ffprobe(path, &ffprobe),
        Err(_) => analyze_with_ffmpeg(path, paths),
    }
}

fn analyze_with_ffprobe(path: &Path, ffprobe: &Path) -> AppResult<VideoInfo> {
    let output = tools::command(ffprobe)
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
        .map_err(|err| {
            AppError::new(
                "process_failed",
                format!("Не удалось запустить ffprobe: {err}"),
            )
        })?;

    if !output.status.success() {
        return Err(AppError::from_process(
            "ffprobe",
            &String::from_utf8_lossy(&output.stderr),
            &String::from_utf8_lossy(&output.stdout),
        ));
    }

    let root: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    let format = root.get("format").cloned().unwrap_or_default();

    let duration = format
        .get("duration")
        .and_then(|v| v.as_str())
        .and_then(|v| v.parse::<f64>().ok())
        .or_else(|| {
            root.get("streams")
                .and_then(|s| s.as_array())
                .and_then(|list| {
                    list.iter().find_map(|stream| {
                        stream
                            .get("duration")
                            .and_then(|v| v.as_str())
                            .and_then(|v| v.parse::<f64>().ok())
                    })
                })
        })
        .unwrap_or(0.0);

    if duration <= 0.0 {
        return Err(AppError::new(
            "invalid_source",
            "Не удалось определить длительность видео (возможно, файл повреждён или его формат не поддерживается).",
        )
        .with_hint("Скачайте файл заново или конвертируйте его в MP4."));
    }

    let streams = root
        .get("streams")
        .and_then(|s| s.as_array())
        .cloned()
        .unwrap_or_default();

    let video = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("video"));
    let audio = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("audio"));

    let (width, height) = video
        .map(|v| {
            (
                v.get("width").and_then(|w| w.as_u64()).unwrap_or(0) as u32,
                v.get("height").and_then(|h| h.as_u64()).unwrap_or(0) as u32,
            )
        })
        .unwrap_or((0, 0));

    let fps = video
        .and_then(parse_rate)
        .or_else(|| video.and_then(|v| v.get("avg_frame_rate").and_then(parse_rate_value)))
        .unwrap_or(30.0);

    let display_name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "видео".to_string());

    let size_bytes = format
        .get("size")
        .and_then(|v| v.as_str())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or_else(|| std::fs::metadata(path).map(|m| m.len()).unwrap_or(0));

    Ok(VideoInfo {
        path: path.display().to_string(),
        display_name,
        duration,
        width,
        height,
        fps,
        has_audio: audio.is_some(),
        video_codec: video
            .and_then(|v| v.get("codec_name").and_then(|c| c.as_str()))
            .unwrap_or("неизвестно")
            .to_string(),
        audio_codec: audio
            .and_then(|a| a.get("codec_name").and_then(|c| c.as_str()))
            .map(str::to_string),
        size_bytes,
        frame_count: (duration * fps).round() as u64,
    })
}

/// Inspects a media file using `ffmpeg -hide_banner -i <path>`.
/// ffmpeg always exits non-zero when invoked with no output file, so we parse
/// stderr directly instead of checking exit status.
fn analyze_with_ffmpeg(path: &Path, paths: &ToolPaths) -> AppResult<VideoInfo> {
    let ffmpeg = tools::ffmpeg(paths)?;
    let output = tools::command(&ffmpeg)
        .args(["-hide_banner", "-i"])
        .arg(path)
        .output()
        .map_err(|err| {
            AppError::new(
                "process_failed",
                format!("Не удалось запустить ffmpeg: {err}"),
            )
        })?;

    let stderr = String::from_utf8_lossy(&output.stderr);
    let size_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    parse_ffmpeg_probe(&stderr, path, size_bytes)
}

fn parse_ffmpeg_probe(stderr: &str, path: &Path, size_bytes: u64) -> AppResult<VideoInfo> {
    let duration = parse_ffmpeg_duration(stderr).unwrap_or(0.0);
    if duration <= 0.0 {
        return Err(AppError::new(
            "invalid_source",
            "Не удалось определить длительность видео (возможно, файл повреждён или его формат не поддерживается).",
        )
        .with_hint("Скачайте файл заново или конвертируйте его в MP4."));
    }

    let mut video_codec: Option<String> = None;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut fps: Option<f64> = None;
    let mut has_audio = false;
    let mut audio_codec: Option<String> = None;

    for line in stderr.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("Stream #") {
            continue;
        }
        if video_codec.is_none() {
            if let Some(after) = trimmed.split_once("Video:").map(|(_, rest)| rest.trim()) {
                video_codec = parse_stream_codec(after);
                if let Some((w, h)) = parse_dimensions(after) {
                    width = w;
                    height = h;
                }
                fps = parse_stream_fps(after);
            }
        }
        if !has_audio {
            if let Some(after) = trimmed.split_once("Audio:").map(|(_, rest)| rest.trim()) {
                has_audio = true;
                audio_codec = parse_stream_codec(after);
            }
        }
    }

    if video_codec.is_none() || width == 0 || height == 0 {
        return Err(AppError::new(
            "invalid_source",
            "FFmpeg не смог прочитать видеопоток. Проверьте файл или выберите другое видео.",
        )
        .with_hint("Скачайте файл заново или конвертируйте его в MP4."));
    }

    let fps = fps.filter(|f| *f > 0.0 && f.is_finite()).unwrap_or(30.0);
    let display_name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "видео".to_string());

    Ok(VideoInfo {
        path: path.display().to_string(),
        display_name,
        duration,
        width,
        height,
        fps,
        has_audio,
        video_codec: video_codec.unwrap_or_else(|| "неизвестно".to_string()),
        audio_codec,
        size_bytes,
        frame_count: (duration * fps).round() as u64,
    })
}

fn parse_ffmpeg_duration(text: &str) -> Option<f64> {
    let idx = text.find("Duration:")?;
    let rest = text[idx + "Duration:".len()..].trim_start();
    let token = rest.split(',').next()?.trim();
    if token.eq_ignore_ascii_case("N/A") {
        return None;
    }
    let mut parts = token.split(':');
    let hours: f64 = parts.next()?.parse().ok()?;
    let minutes: f64 = parts.next()?.parse().ok()?;
    let seconds: f64 = parts.next()?.parse().ok()?;
    let total = hours * 3600.0 + minutes * 60.0 + seconds;
    if total.is_finite() && total > 0.0 {
        Some(total)
    } else {
        None
    }
}

fn parse_stream_codec(after_type: &str) -> Option<String> {
    let token = after_type
        .split(|c: char| c.is_whitespace() || c == ',' || c == '(')
        .find(|s| !s.is_empty())?;
    Some(token.to_string())
}

fn parse_dimensions(after_video: &str) -> Option<(u32, u32)> {
    // Dimensions appear as a comma-separated field token, e.g. `1920x1080` or
    // `1920x1080 [SAR 1:1 DAR 16:9]`. Checking token boundaries avoids `0x0`
    // and hex identifiers like `0x0001`.
    for field in after_video.split(',') {
        for token in field.split_whitespace() {
            let clean = token.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']'));
            let Some((w_str, h_str)) = clean.split_once('x') else {
                continue;
            };
            if w_str.len() < 2
                || w_str.len() > 5
                || h_str.len() < 2
                || h_str.len() > 5
                || !w_str.bytes().all(|b| b.is_ascii_digit())
                || !h_str.bytes().all(|b| b.is_ascii_digit())
            {
                continue;
            }
            if let (Ok(w), Ok(h)) = (w_str.parse::<u32>(), h_str.parse::<u32>()) {
                if w >= 16 && h >= 16 {
                    return Some((w, h));
                }
            }
        }
    }
    None
}

fn parse_stream_fps(after_video: &str) -> Option<f64> {
    let parse_unit = |unit: &str| -> Option<f64> {
        for field in after_video.split(',') {
            let trimmed = field.trim();
            if let Some(num_str) = trimmed.strip_suffix(unit) {
                if let Ok(value) = num_str.trim().parse::<f64>() {
                    if value.is_finite() && value > 0.0 {
                        return Some(value);
                    }
                }
            }
        }
        None
    };
    parse_unit(" fps").or_else(|| parse_unit(" tbr"))
}

fn parse_rate(stream: &serde_json::Value) -> Option<f64> {
    stream.get("r_frame_rate").and_then(parse_rate_value)
}

fn parse_rate_value(value: &serde_json::Value) -> Option<f64> {
    let raw = value.as_str()?;
    let (num, den) = raw.split_once('/')?;
    let num: f64 = num.parse().ok()?;
    let den: f64 = den.parse().ok()?;
    if den == 0.0 || num == 0.0 {
        return None;
    }
    Some(num / den)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_standard_mp4_ffmpeg_probe() {
        let stderr = "\
Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'sample.mp4':
  Metadata:
    major_brand     : isom
  Duration: 00:01:23.45, start: 0.000000, bitrate: 1500 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709), 1920x1080 [SAR 1:1 DAR 16:9], 1300 kb/s, 29.97 fps, 29.97 tbr, 30k tbn (default)
  Stream #0:1[0x2](eng): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo, fltp, 192 kb/s (default)
At least one output file must be specified
";
        let info = parse_ffmpeg_probe(stderr, Path::new("C:\\videos\\sample.mp4"), 123456)
            .expect("valid probe");
        assert!((info.duration - 83.45).abs() < 1e-6);
        assert_eq!((info.width, info.height), (1920, 1080));
        assert!((info.fps - 29.97).abs() < 1e-6);
        assert!(info.has_audio);
        assert_eq!(info.video_codec, "h264");
        assert_eq!(info.audio_codec.as_deref(), Some("aac"));
        assert_eq!(info.size_bytes, 123456);
        assert_eq!(info.display_name, "sample.mp4");
    }

    #[test]
    fn parses_silent_video_without_audio() {
        let stderr = "\
Input #0, matroska,webm, from 'silent.mkv':
  Duration: 00:00:10.50, start: 0.000000, bitrate: 800 kb/s
  Stream #0:0: Video: vp9 (Profile 0), yuv420p(tv), 1280x720, 60 tbr, 1k tbn
";
        let info = parse_ffmpeg_probe(stderr, Path::new("silent.mkv"), 9999)
            .expect("silent video valid");
        assert!((info.duration - 10.5).abs() < 1e-6);
        assert_eq!((info.width, info.height), (1280, 720));
        assert!((info.fps - 60.0).abs() < 1e-6);
        assert!(!info.has_audio);
        assert_eq!(info.audio_codec, None);
        assert_eq!(info.video_codec, "vp9");
    }

    #[test]
    fn rejects_invalid_ffmpeg_probe_output() {
        let err = parse_ffmpeg_probe(
            "corrupt.mp4: Invalid data found when processing input\n",
            Path::new("corrupt.mp4"),
            0,
        )
        .expect_err("should fail");
        assert_eq!(err.code, "invalid_source");

        let no_video = "\
Input #0, mp3, from 'audio.mp3':
  Duration: 00:00:12.00, start: 0.000000, bitrate: 128 kb/s
  Stream #0:0: Audio: mp3, 44100 Hz, stereo, fltp, 128 kb/s
";
        let err = parse_ffmpeg_probe(no_video, Path::new("audio.mp3"), 5000)
            .expect_err("no video stream");
        assert_eq!(err.code, "invalid_source");
    }
}
