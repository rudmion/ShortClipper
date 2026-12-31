//! Background composition for the output canvas: solid colour, static image
//! or a blurred copy of the source frame. Produces the ffmpeg filter graph
//! that ffmpeg executes during rendering.

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum BackgroundKind {
    Solid,
    Image,
    Blur,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackgroundConfig {
    pub kind: BackgroundKind,
    /// `#RRGGBB` — used by `solid`.
    pub color: String,
    /// Absolute path of the still image — used by `image`.
    pub image_path: Option<String>,
    /// 0..100 slider value, mapped to a gaussian sigma for `blur`.
    pub blur_strength: f64,
}

impl Default for BackgroundConfig {
    fn default() -> Self {
        Self {
            kind: BackgroundKind::Solid,
            color: "#0B0B0F".to_string(),
            image_path: None,
            blur_strength: 40.0,
        }
    }
}

/// Everything ffmpeg needs beyond the source file.
#[derive(Debug)]
pub struct FilterPlan {
    /// Extra inputs (e.g. a still image for `BackgroundKind::Image`).
    pub extra_input_args: Vec<String>,
    /// `-filter_complex` graph producing `[vout]`.
    pub filter_complex: String,
}

pub fn build(
    background: &BackgroundConfig,
    canvas_w: u32,
    canvas_h: u32,
    duration: f64,
    source_fps: f64,
    ass_path: Option<&Path>,
) -> Result<FilterPlan, String> {
    let w = canvas_w.max(2);
    let h = canvas_h.max(2);
    // Keep dimensions even so yuv420p encoding never fails.
    let w = w - (w % 2);
    let h = h - (h % 2);

    let mut extra_input_args: Vec<String> = Vec::new();

    let mut chain = match background.kind {
        BackgroundKind::Solid => {
            let color = hex_to_ffmpeg(&background.color);
            format!(
                "[0:v]setpts=PTS-STARTPTS,scale={w}:{h}:force_original_aspect_ratio=decrease,\
pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color={color},setsar=1"
            )
        }
        BackgroundKind::Image => {
            let path = background
                .image_path
                .as_ref()
                .filter(|p| !p.trim().is_empty())
                .ok_or_else(|| "Choose a background image first.".to_string())?;
            if !Path::new(path).is_file() {
                return Err(format!("Background image not found: {path}"));
            }
            let fps = if source_fps.is_finite() {
                source_fps.clamp(1.0, 120.0)
            } else {
                30.0
            };
            extra_input_args.extend([
                "-loop".to_string(),
                "1".to_string(),
                "-framerate".to_string(),
                format!("{fps:.3}"),
                "-t".to_string(),
                format!("{duration:.3}"),
                "-i".to_string(),
                path.clone(),
            ]);
            format!(
                "[1:v]scale={w}:{h}:force_original_aspect_ratio=increase,\
crop={w}:{h},setsar=1,setpts=PTS-STARTPTS[bgsrc];\
[0:v]setpts=PTS-STARTPTS,scale={w}:{h}:force_original_aspect_ratio=decrease,setsar=1[fgsrc];\
[bgsrc][fgsrc]overlay=(W-w)/2:(H-h)/2:shortest=1"
            )
        }
        BackgroundKind::Blur => {
            let bw = ((w / 4).max(64)) & !1;
            let bh = ((h / 4).max(64)) & !1;
            let sigma = (background.blur_strength.clamp(1.0, 100.0) * 0.3).clamp(1.0, 40.0);
            format!(
                "[0:v]setpts=PTS-STARTPTS,split=2[bg_in][fg_in];\
[bg_in]scale={bw}:{bh}:force_original_aspect_ratio=increase,\
crop={bw}:{bh},gblur=sigma={sigma:.1},scale={w}:{h}:flags=bilinear,setsar=1[bgsrc];\
[fg_in]scale={w}:{h}:force_original_aspect_ratio=decrease,setsar=1[fgsrc];\
[bgsrc][fgsrc]overlay=(W-w)/2:(H-h)/2:shortest=1"
            )
        }
    };

    if let Some(ass) = ass_path {
        chain.push_str(&format!(",ass=filename='{}'", escape_filter_path(ass)));
    }

    chain.push_str(",format=yuv420p[vout]");

    Ok(FilterPlan {
        extra_input_args,
        filter_complex: chain,
    })
}

/// ffmpeg filtergraph-safe path: forward slashes and escaped special characters.
fn escape_filter_path(path: &Path) -> String {
    path.display()
        .to_string()
        .replace('\\', "/")
        .replace(':', "\\:")
        .replace('\'', "\\'")
        .replace('[', "\\[")
        .replace(']', "\\]")
        .replace(',', "\\,")
        .replace(';', "\\;")
}

fn hex_to_ffmpeg(hex: &str) -> String {
    let clean = hex.trim().trim_start_matches('#');
    match clean.len() {
        6 if u32::from_str_radix(clean, 16).is_ok() => format!("0x{}", clean.to_ascii_uppercase()),
        3 if u32::from_str_radix(clean, 16).is_ok() => {
            let chars: Vec<char> = clean.to_ascii_uppercase().chars().collect();
            format!(
                "0x{}{}{}{}{}{}",
                chars[0], chars[0], chars[1], chars[1], chars[2], chars[2]
            )
        }
        _ => "0x000000".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(kind: BackgroundKind) -> BackgroundConfig {
        BackgroundConfig {
            kind,
            color: "#112233".into(),
            image_path: Some("C:\\media\\bg.png".into()),
            blur_strength: 50.0,
        }
    }

    #[test]
    fn solid_background_uses_pad_without_extra_input() {
        let plan = build(&config(BackgroundKind::Solid), 1080, 1920, 12.5, 30.0, None)
            .expect("solid plan");
        assert!(plan.extra_input_args.is_empty(), "solid needs no lavfi input");
        assert!(plan.filter_complex.contains("pad=1080:1920:"));
        assert!(plan.filter_complex.contains("color=0x112233"));
        assert!(plan.filter_complex.contains("format=yuv420p[vout]"));
    }

    #[test]
    fn blur_background_uses_split_and_downscaled_gblur() {
        let plan = build(&config(BackgroundKind::Blur), 1080, 1920, 10.0, 30.0, None)
            .expect("blur plan");
        assert!(plan.extra_input_args.is_empty(), "blur needs no extra input");
        assert!(plan.filter_complex.contains("split=2[bg_in][fg_in]"));
        assert!(plan.filter_complex.contains("scale=270:480:"));
        assert!(plan.filter_complex.contains("gblur=sigma=15.0"));
        assert!(plan.filter_complex.contains("overlay=(W-w)/2:(H-h)/2:shortest=1"));
        assert_eq!(plan.filter_complex.matches("[0:v]").count(), 1);
    }

    #[test]
    fn missing_image_reports_an_actionable_error() {
        let mut cfg = config(BackgroundKind::Image);
        cfg.image_path = None;
        let error = build(&cfg, 1920, 1080, 10.0, 30.0, None).expect_err("no image");
        assert!(error.contains("background image"));
    }

    #[test]
    fn subtitle_path_is_filter_escaped() {
        let plan = build(
            &config(BackgroundKind::Blur),
            1080,
            1920,
            10.0,
            30.0,
            Some(Path::new("C:\\my work\\[clip],1;2\\clip-1.ass")),
        )
        .expect("plan");
        assert!(plan
            .filter_complex
            .contains("ass=filename='C\\:/my work/\\[clip\\]\\,1\\;2/clip-1.ass'"));
    }

    #[test]
    fn dimensions_are_forced_even_for_yuv420p() {
        let plan = build(&config(BackgroundKind::Solid), 1081, 1921, 5.0, 30.0, None)
            .expect("plan");
        assert!(plan.filter_complex.contains("scale=1080:1920:"));
        assert!(plan.filter_complex.contains("pad=1080:1920:"));
    }

    #[test]
    fn hex_helpers_normalise_short_and_invalid_values() {
        assert_eq!(hex_to_ffmpeg("#abc"), "0xAABBCC");
        assert_eq!(hex_to_ffmpeg("zzz"), "0x000000");
    }
}
