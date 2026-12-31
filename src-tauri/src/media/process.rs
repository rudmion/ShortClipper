//! Small helpers for driving external processes without a shell.

use crate::error::{AppError, AppResult};
use crate::media::tools;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::process::Stdio;

/// Spawn a process, streaming each stdout line to `on_line`.
///
/// Used for `-progress pipe:1` style reporting. stderr is drained on a
/// background thread so a chatty child can never fill its pipe buffer and
/// deadlock the pipeline.
pub struct StreamedProcess {
    pub status: std::process::ExitStatus,
    pub stderr: String,
}

pub fn spawn_streaming<F>(
    bin: &Path,
    args: &[String],
    on_line: &mut F,
) -> AppResult<StreamedProcess>
where
    F: FnMut(&str),
{
    spawn_streaming_with_env(bin, args, &[], on_line)
}

/// Like [`spawn_streaming`], but applies extra environment variables to the
/// child process (for example `PYTHONUTF8=1` for Python CLIs on Windows).
pub fn spawn_streaming_with_env<F>(
    bin: &Path,
    args: &[String],
    envs: &[(&str, &str)],
    on_line: &mut F,
) -> AppResult<StreamedProcess>
where
    F: FnMut(&str),
{
    let mut cmd = tools::command(bin);
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    for (k, v) in envs {
        cmd.env(k, v);
    }

    let mut child = cmd.spawn().map_err(|err| {
        AppError::new(
            "process_failed",
            format!("Could not start {}: {err}", bin.display()),
        )
    })?;

    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| AppError::internal("missing stderr pipe"))?;
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = String::new();
        drain_lines(stderr_pipe, |line| {
            buf.push_str(line);
            buf.push('\n');
        });
        buf
    });

    if let Some(stdout_pipe) = child.stdout.take() {
        drain_lines(stdout_pipe, on_line);
    }

    let status = child.wait()?;
    let stderr = stderr_handle.join().unwrap_or_default();
    Ok(StreamedProcess { status, stderr })
}

/// Like [`spawn_streaming`], but forwards both stdout and stderr lines to
/// `on_line` in real time while still collecting the full stderr output for
/// error reporting. Useful for tools like `whisper-cli` that report progress
/// on stderr.
pub fn spawn_streaming_with_stderr<F, G>(
    bin: &Path,
    args: &[String],
    envs: &[(&str, &str)],
    on_stdout: &mut F,
    mut on_stderr: G,
) -> AppResult<StreamedProcess>
where
    F: FnMut(&str),
    G: FnMut(&str) + Send + 'static,
{
    let mut cmd = tools::command(bin);
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    for (k, v) in envs {
        cmd.env(k, v);
    }

    let mut child = cmd.spawn().map_err(|err| {
        AppError::new(
            "process_failed",
            format!("Could not start {}: {err}", bin.display()),
        )
    })?;

    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| AppError::internal("missing stderr pipe"))?;
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = String::new();
        drain_lines(stderr_pipe, |line| {
            buf.push_str(line);
            buf.push('\n');
            on_stderr(line);
        });
        buf
    });

    if let Some(stdout_pipe) = child.stdout.take() {
        drain_lines(stdout_pipe, on_stdout);
    }

    let status = child.wait()?;
    let stderr = stderr_handle.join().unwrap_or_default();
    Ok(StreamedProcess { status, stderr })
}

/// Reads a child's pipe until EOF, handing every line to `on_line`.
///
/// The pipe must stay open for the child's entire lifetime: if this loop
/// exits early, the child's next stdout/stderr write fails — on Windows with
/// `[Errno 22] Invalid argument`, which yt-dlp reports as
/// "Unable to download video" plus "Exception ignored while flushing
/// sys.stdout". Two safeguards keep that from happening:
///
/// * bytes are decoded *lossily* per line, so output in the system locale
///   encoding (yt-dlp prints titles as cp1251 on Russian Windows) can never
///   end the loop — `BufRead::lines()` would stop at the first non-UTF-8
///   byte;
/// * a panicking `on_line` is caught and only disables further callbacks —
///   draining continues so the pipe is never dropped while the child runs.
pub(crate) fn drain_lines<R: Read, F: FnMut(&str)>(pipe: R, mut on_line: F) {
    let mut reader = BufReader::new(pipe);
    let mut buf: Vec<u8> = Vec::new();
    let mut callback_alive = true;
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            // EOF, or the pipe is already broken — nothing left to drain.
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        while matches!(buf.last(), Some(b'\n') | Some(b'\r')) {
            buf.pop();
        }
        if !callback_alive {
            continue;
        }
        let line = String::from_utf8_lossy(&buf);
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| on_line(line.as_ref())));
        if result.is_err() {
            callback_alive = false;
        }
    }
}

/// Parse `out_time_ms=` / `out_time=` progress output into seconds.
pub fn out_time_seconds(line: &str) -> Option<f64> {
    let (key, value) = line.trim().split_once('=')?;
    match key {
        // ffmpeg reports microseconds under the `out_time_ms` key.
        "out_time_us" | "out_time_ms" => value
            .trim()
            .parse::<f64>()
            .ok()
            .map(|micros| micros / 1_000_000.0),
        "out_time" => {
            let parts: Vec<&str> = value.trim().split(':').collect();
            if parts.len() != 3 {
                return None;
            }
            let hours: f64 = parts[0].parse().ok()?;
            let minutes: f64 = parts[1].parse().ok()?;
            let seconds: f64 = parts[2].parse().ok()?;
            Some(hours * 3600.0 + minutes * 60.0 + seconds)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression: a child that emits non-UTF-8 bytes (yt-dlp prints titles
    /// in the system locale encoding on Russian Windows) followed by plenty
    /// of output must still be drained to the end — the old `lines() +
    /// map_while(Result::ok)` reader stopped at the first bad byte, dropped
    /// the pipe and made yt-dlp fail with `[Errno 22] Invalid argument`.
    #[test]
    fn streaming_drains_stdout_containing_invalid_utf8() {
        // Child mode (signalled by an extra positional filter that libtest
        // simply ignores): paint cp1251-ish garbage, then 500 progress lines.
        // Every write only succeeds while the parent keeps the pipe open.
        if std::env::args().any(|arg| arg == "SC_STREAM_CHILD") {
            use std::io::Write;
            let mut out = std::io::stdout().lock();
            out.write_all(&[0xC0, 0xC1, 0xFB]).unwrap(); // invalid as UTF-8
            out.write_all(b" Destination\n").unwrap();
            for i in 0..500 {
                writeln!(out, "[download]  {i}.0% of 10.00MiB").unwrap();
            }
            out.flush().unwrap();
            std::process::exit(0);
        }

        let exe = std::env::current_exe().expect("test binary path");
        let mut progress_lines = 0usize;
        let result = spawn_streaming(
            &exe,
            &[
                "media::process::tests::streaming_drains_stdout_containing_invalid_utf8".to_string(),
                "SC_STREAM_CHILD".to_string(),
                "--exact".to_string(),
                "--nocapture".to_string(),
            ],
            &mut |line| {
                if line.starts_with("[download]") {
                    progress_lines += 1;
                }
            },
        )
        .expect("spawn_streaming runs");

        assert!(
            result.status.success(),
            "child must exit cleanly — its writes failed: {}",
            result.stderr
        );
        assert_eq!(
            progress_lines, 500,
            "every line after the invalid UTF-8 bytes must arrive"
        );
    }
}
