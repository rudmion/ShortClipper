//! Discovery + introspection of the external tools the pipeline shells out to.
//!
//! ShortClipper keeps every piece of *business* logic in Rust, but the heavy
//! media lifting (decode/encode, download, speech-to-text) is delegated to the
//! battle-tested CLIs: ffmpeg, ffprobe, yt-dlp and whisper.cpp. This module is
//! the single place that knows how to find them.

use crate::config::ToolPaths;
use crate::error::{AppError, AppResult};
use serde::Serialize;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolInfo {
    pub key: String,
    pub label: String,
    pub available: bool,
    pub path: Option<String>,
    pub version: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolStatus {
    pub ffmpeg: ToolInfo,
    pub ffprobe: ToolInfo,
    pub yt_dlp: ToolInfo,
    pub whisper: ToolInfo,
}

const EXTRA_DIRS: &[&str] = &[
    "C:\\ffmpeg\\bin",
    "C:\\Program Files\\ffmpeg\\bin",
    "C:\\ProgramData\\chocolatey\\bin",
    "C:\\ProgramData\\chocoportable",
    "C:\\Users\\Public\\scoop\\shims",
];

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Creates a `Command` that suppresses flashing console windows on Windows.
pub fn command(bin: impl AsRef<OsStr>) -> Command {
    let mut cmd = Command::new(bin);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Resolve a binary: explicit override first, then `<config_dir>/tools`
/// recursively, then `PATH`, then well-known install locations on Windows
/// (including WinGet packages recursively and Python `Scripts` folders).
pub fn resolve(override_path: Option<&str>, candidates: &[&str]) -> Option<PathBuf> {
    if let Some(raw) = override_path {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let path = PathBuf::from(trimmed);
            if path.is_file() {
                return Some(path);
            }
        }
    }

    let stems: Vec<String> = candidates
        .iter()
        .map(|c| {
            let lower = c.to_ascii_lowercase();
            lower.strip_suffix(".exe").unwrap_or(&lower).to_string()
        })
        .collect();
    let stem_refs: Vec<&str> = stems.iter().map(String::as_str).collect();

    // App-local tool folders: a binary dropped next to the executable or
    // unpacked recursively under `<config_dir>/tools` (e.g.
    // `tools/Release/whisper-cli.exe`) is found without touching PATH.
    let tools_dir = crate::config::config_dir().join("tools");
    if let Some(found) = find_binary(&tools_dir, &stem_refs, 4) {
        return Some(found);
    }

    for candidate in candidates {
        if let Some(found) = find_in_path(candidate) {
            return Some(found);
        }
    }

    #[cfg(windows)]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            let packages = PathBuf::from(local)
                .join("Microsoft")
                .join("WinGet")
                .join("Packages");
            if let Some(found) = find_binary(&packages, &stem_refs, 3) {
                return Some(found);
            }
        }
    }

    None
}

fn find_in_path(binary: &str) -> Option<PathBuf> {
    let raw_path = std::env::var_os("PATH").unwrap_or_default();
    let is_windows = cfg!(windows);
    let exts: Vec<String> = if is_windows {
        // Restrict to runnable CLI extensions — PATHEXT also includes `.CPL`
        // (Control Panel applets), which would falsely match `System32\main.cpl`
        // when looking for whisper.cpp's legacy `main` binary.
        let allowed = [".exe", ".cmd", ".bat", ".com"];
        let from_env: Vec<String> = std::env::var("PATHEXT")
            .unwrap_or_else(|_| ".EXE;.CMD;.BAT;.COM".to_string())
            .split(';')
            .map(|e| e.trim().to_ascii_lowercase())
            .filter(|e| allowed.contains(&e.as_str()))
            .collect();
        if from_env.is_empty() {
            allowed.iter().map(|s| (*s).to_string()).collect()
        } else {
            from_env
        }
    } else {
        vec![String::new()]
    };

    let mut dirs: Vec<PathBuf> = std::env::split_paths(&raw_path).collect();
    if is_windows {
        // Add Python `Scripts` dirs adjacent to PATH entries (e.g. `D:\Python 3.11\Scripts`).
        let mut extra_scripts = Vec::new();
        for dir in &dirs {
            let scripts = dir.join("Scripts");
            if scripts.is_dir() {
                extra_scripts.push(scripts);
            }
        }
        dirs.extend(extra_scripts);

        dirs.extend(EXTRA_DIRS.iter().map(PathBuf::from));
        for py_root in discover_python_roots() {
            let scripts = py_root.join("Scripts");
            if scripts.is_dir() {
                dirs.push(scripts);
            }
        }
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            let winget = PathBuf::from(local).join("Microsoft").join("WinGet");
            dirs.push(winget.join("Links"));
        }
        if let Some(user) = dirs::home_dir() {
            dirs.push(user.join(".cargo").join("bin"));
            dirs.push(user.join("scoop").join("shims"));
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.to_path_buf());
        }
    }

    for dir in dirs {
        // Exact name first (POSIX and already-suffixed Windows names).
        let direct = dir.join(binary);
        if direct.is_file() {
            return Some(direct);
        }
        if is_windows {
            for ext in &exts {
                let suffixed = dir.join(format!("{binary}{ext}"));
                if suffixed.is_file() {
                    return Some(suffixed);
                }
            }
        }
    }
    None
}

/// Discovers common Python installation root folders without spawning a process.
#[cfg(windows)]
fn discover_python_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut scan_parents = vec![PathBuf::from("C:\\"), PathBuf::from("D:\\")];
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        scan_parents.push(PathBuf::from(local).join("Programs").join("Python"));
    }

    for parent in scan_parents {
        let Ok(entries) = std::fs::read_dir(&parent) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if name.starts_with("python") {
                roots.push(path);
            }
        }
    }

    if let Some(raw_path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&raw_path) {
            if dir.join("python.exe").is_file() || dir.join("yt-dlp.exe").is_file() {
                roots.push(dir.clone());
                if let Some(parent) = dir.parent() {
                    roots.push(parent.to_path_buf());
                }
            }
        }
    }

    roots
}

#[cfg(not(windows))]
fn discover_python_roots() -> Vec<PathBuf> {
    Vec::new()
}

/// Fallback lookup for the ffmpeg binary bundled with Python's `imageio-ffmpeg`.
/// Result is cached for the lifetime of the process so we never re-probe.
fn find_imageio_ffmpeg() -> Option<PathBuf> {
    static CACHED: OnceLock<Option<PathBuf>> = OnceLock::new();
    CACHED.get_or_init(probe_imageio_ffmpeg).clone()
}

fn probe_imageio_ffmpeg() -> Option<PathBuf> {
    // 1. Fast filesystem scan (no subprocess spawn).
    for root in discover_python_roots() {
        for site in [("Lib", "site-packages"), ("lib", "site-packages")] {
            let binaries = root
                .join(site.0)
                .join(site.1)
                .join("imageio_ffmpeg")
                .join("binaries");
            if let Some(found) = find_ffmpeg_in_dir(&binaries) {
                return Some(found);
            }
        }
    }

    // 2. Fallback: ask Python directly (covers virtualenvs / custom installs).
    #[cfg(windows)]
    let candidates: &[(&str, &[&str])] = &[
        ("py", &["-3", "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"]),
        ("python", &["-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"]),
    ];
    #[cfg(not(windows))]
    let candidates: &[(&str, &[&str])] = &[
        ("python3", &["-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"]),
        ("python", &["-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"]),
    ];

    for (bin, args) in candidates {
        let Ok(output) = command(bin).args(*args).output() else {
            continue;
        };
        if !output.status.success() {
            continue;
        }
        let text = String::from_utf8_lossy(&output.stdout);
        if let Some(line) = text.lines().map(str::trim).find(|l| !l.is_empty()) {
            let path = PathBuf::from(line);
            if path.is_file() {
                return Some(path);
            }
        }
    }

    None
}

fn find_ffmpeg_in_dir(dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut matches: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|path| {
            if !path.is_file() {
                return false;
            }
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if cfg!(windows) {
                name.starts_with("ffmpeg") && name.ends_with(".exe")
            } else {
                name.starts_with("ffmpeg")
            }
        })
        .collect();
    matches.sort();
    matches.pop()
}

pub fn ffmpeg(paths: &ToolPaths) -> AppResult<PathBuf> {
    resolve(paths.ffmpeg.as_deref(), &["ffmpeg"])
        .or_else(find_imageio_ffmpeg)
        .ok_or_else(|| {
            AppError::tool_missing(
                "ffmpeg",
                "Установите ffmpeg (https://ffmpeg.org/download.html) или укажите его путь в разделе Настройки → Инструменты.",
            )
        })
}

pub fn ffprobe(paths: &ToolPaths) -> AppResult<PathBuf> {
    resolve(paths.ffprobe.as_deref(), &["ffprobe"]).ok_or_else(|| {
        AppError::tool_missing(
            "ffprobe",
            "ffprobe поставляется вместе с ffmpeg — установите ffmpeg или укажите его путь в разделе Настройки → Инструменты.",
        )
    })
}

pub fn yt_dlp(paths: &ToolPaths) -> AppResult<PathBuf> {
    resolve(paths.yt_dlp.as_deref(), &["yt-dlp", "yt-dlp.exe"]).ok_or_else(|| {
        AppError::tool_missing(
            "yt-dlp",
            "Установите yt-dlp (https://github.com/yt-dlp/yt-dlp), чтобы скачивать видео по ссылкам.",
        )
    })
}

/// Every whisper.cpp-flavoured binary we know how to drive.
pub fn whisper(paths: &ToolPaths) -> AppResult<PathBuf> {
    resolve(
        paths.whisper.as_deref(),
        &["whisper-cli", "whisper-cpp", "main", "whisper"],
    )
    .ok_or_else(|| {
        AppError::tool_missing(
            "whisper",
            "Установите whisper.cpp (whisper-cli) для автогенерации субтитров или укажите его путь в разделе Настройки → Инструменты.",
        )
    })
}

/// whisper.cpp binaries we recognise, in priority order.
const WHISPER_BINARIES: &[&str] = &["whisper-cli", "whisper-cpp", "main", "whisper"];

/// Prebuilt whisper.cpp release archives (Windows x64).
/// `v1.9.6` (latest) is source-only with no binary assets, so pinned build
/// tags that ship `whisper-bin-x64.zip` are tried first.
fn whisper_release_urls() -> Vec<&'static str> {
    vec![
        "https://github.com/ggml-org/whisper.cpp/releases/download/b5907/whisper-bin-x64.zip",
        "https://github.com/ggml-org/whisper.cpp/releases/download/b5454/whisper-bin-x64.zip",
        "https://github.com/ggml-org/whisper.cpp/releases/download/b5130/whisper-bin-x64.zip",
        "https://github.com/ggml-org/whisper.cpp/releases/latest/download/whisper-bin-x64.zip",
    ]
}

/// Like [`whisper`], but when nothing is found on the system it downloads a
/// prebuilt whisper.cpp CLI into `<config dir>/tools` so subtitle generation
/// works without a manual install. Falls back to the normal "install it"
/// error when the download is unavailable (offline, non-Windows, …).
pub fn ensure_whisper(paths: &ToolPaths) -> AppResult<PathBuf> {
    if let Ok(found) = whisper(paths) {
        return Ok(found);
    }
    if let Some(found) = provision_whisper() {
        return Ok(found);
    }
    whisper(paths)
}

/// Unpacks (once) and returns a whisper.cpp binary under `<config dir>/tools`.
#[cfg(windows)]
fn provision_whisper() -> Option<PathBuf> {
    let dir = crate::config::config_dir().join("tools");
    std::fs::create_dir_all(&dir).ok()?;

    if let Some(found) = find_binary(&dir, WHISPER_BINARIES, 4) {
        return Some(found);
    }

    let archive = dir.join("whisper-bin.zip");
    let downloaded = whisper_release_urls()
        .into_iter()
        .any(|url| download_to(url, &archive));
    if !downloaded || !extract_zip(&archive, &dir) {
        let _ = std::fs::remove_file(&archive);
        return None;
    }
    let _ = std::fs::remove_file(&archive);
    find_binary(&dir, WHISPER_BINARIES, 4)
}

#[cfg(not(windows))]
fn provision_whisper() -> Option<PathBuf> {
    None
}

/// Recursively looks for one of `names` (case-insensitive stem, optional `.exe`
/// suffix) under `dir`, up to `max_depth` directory levels deep, honoring the
/// priority order of `names` (e.g. `whisper-cli.exe` always wins over the
/// deprecated `main.exe` stub in whisper.cpp release archives).
fn find_binary(dir: &Path, names: &[&str], max_depth: u32) -> Option<PathBuf> {
    fn walk(
        dir: &Path,
        names: &[&str],
        depth: u32,
        max_depth: u32,
        best: &mut Option<(usize, u32, PathBuf)>,
    ) {
        if depth > max_depth {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut subdirs = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                subdirs.push(path);
                continue;
            }
            let Some(file_name) = path.file_name() else {
                continue;
            };
            let name = file_name.to_string_lossy().to_ascii_lowercase();
            let stem = name.strip_suffix(".exe").unwrap_or(name.as_str());
            if let Some(priority) = names.iter().position(|candidate| *candidate == stem) {
                let is_better = match best {
                    None => true,
                    Some((best_prio, best_depth, _)) => {
                        (priority, depth) < (*best_prio, *best_depth)
                    }
                };
                if is_better {
                    *best = Some((priority, depth, path));
                    if priority == 0 && depth == 0 {
                        return;
                    }
                }
            }
        }
        for sub in subdirs {
            walk(&sub, names, depth + 1, max_depth, best);
        }
    }
    if !dir.is_dir() {
        return None;
    }
    let mut best = None;
    walk(dir, names, 0, max_depth, &mut best);
    best.map(|(_, _, path)| path)
}

#[cfg(windows)]
fn ps_escape(value: &str) -> String {
    value.replace('\'', "''")
}

/// Downloads `url` to `dest` using the platform's built-in HTTP tool.
pub(crate) fn download_to(url: &str, dest: &Path) -> bool {
    if let Some(parent) = dest.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::remove_file(dest);

    let ok = {
        #[cfg(windows)]
        {
            let script = format!(
                "$ErrorActionPreference='Stop'; \
                 $ProgressPreference='SilentlyContinue'; \
                 [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; \
                 Invoke-WebRequest -Uri '{url}' -OutFile '{dest}' -UseBasicParsing",
                url = ps_escape(url),
                dest = ps_escape(&dest.display().to_string())
            );
            let status = command("powershell")
                .args(["-NoProfile", "-NonInteractive", "-Command", &script])
                .status();
            matches!(status, Ok(code) if code.success())
        }
        #[cfg(not(windows))]
        {
            let status = command("curl")
                .args([
                    "-L",
                    "--fail",
                    "-sS",
                    "-o",
                    &dest.display().to_string(),
                    url,
                ])
                .status();
            matches!(status, Ok(code) if code.success())
        }
    };

    let valid = ok
        && dest.is_file()
        && std::fs::metadata(dest).map(|m| m.len() > 0).unwrap_or(false);
    if !valid {
        let _ = std::fs::remove_file(dest);
    }
    valid
}

/// Unpacks a `.zip` archive into `dir` with the platform's built-in tool.
#[cfg(windows)]
fn extract_zip(archive: &Path, dir: &Path) -> bool {
    let script = format!(
        "$ErrorActionPreference='Stop'; \
         $ProgressPreference='SilentlyContinue'; \
         Expand-Archive -Path '{archive}' -DestinationPath '{dir}' -Force",
        archive = ps_escape(&archive.display().to_string()),
        dir = ps_escape(&dir.display().to_string())
    );
    let status = command("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .status();
    matches!(status, Ok(code) if code.success())
}

#[cfg(not(windows))]
fn extract_zip(archive: &Path, dir: &Path) -> bool {
    let status = command("unzip")
        .args([
            "-o",
            &archive.display().to_string(),
            "-d",
            &dir.display().to_string(),
        ])
        .status();
    matches!(status, Ok(code) if code.success())
}

fn first_line(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(|line| line.to_string())
}

fn version_of(bin: &Path, args: &[&str]) -> Option<String> {
    let output = command(bin).args(args).output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    let text = if text.trim().is_empty() {
        String::from_utf8_lossy(&output.stderr)
    } else {
        text
    };
    first_line(&text)
}

fn info(key: &str, label: &str, bin: Option<PathBuf>, version_args: &[&str]) -> ToolInfo {
    let (available, path, version) = match bin {
        Some(path) => {
            let version = version_of(&path, version_args);
            (true, Some(path.display().to_string()), version)
        }
        None => (false, None, None),
    };
    ToolInfo {
        key: key.to_string(),
        label: label.to_string(),
        available,
        path,
        version,
    }
}

/// Snapshot of tool availability, shown in the settings panel and the
/// Analytics tab so the user knows what the app can do on this machine.
pub fn status(paths: &ToolPaths) -> ToolStatus {
    ToolStatus {
        ffmpeg: info(
            "ffmpeg",
            "FFmpeg",
            resolve(paths.ffmpeg.as_deref(), &["ffmpeg"]).or_else(find_imageio_ffmpeg),
            &["-version"],
        ),
        ffprobe: info(
            "ffprobe",
            "FFprobe",
            resolve(paths.ffprobe.as_deref(), &["ffprobe"]),
            &["-version"],
        ),
        yt_dlp: info(
            "ytDlp",
            "yt-dlp",
            resolve(paths.yt_dlp.as_deref(), &["yt-dlp", "yt-dlp.exe"]),
            &["--version"],
        ),
        whisper: info(
            "whisper",
            "Whisper.cpp",
            resolve(
                paths.whisper.as_deref(),
                &["whisper-cli", "whisper-cpp", "main", "whisper"],
            ),
            &["--help"],
        ),
    }
}
