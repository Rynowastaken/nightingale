//! Rotating file logger shared by the Tauri desktop app and standalone server.
//!
//! Keeps the active session at `<log_dir>/nightingale.log` so existing readers
//! (e.g. Settings → Log) continue to work unchanged, while rotating any prior
//! non-empty `nightingale.log` into a timestamped archive
//! (`nightingale-YYYYMMDD-HHMMSS[.N].log`) on launch instead of truncating it.
//! Archived logs are pruned oldest-first to stay within both the file-count
//! cap and the total-size cap without ever removing the active session file.

use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

pub const ACTIVE_LOG_FILENAME: &str = "nightingale.log";
pub const DEFAULT_MAX_LOG_FILES: usize = 10;
pub const DEFAULT_MAX_LOG_TOTAL_BYTES: u64 = 50 * 1024 * 1024; // 50 MiB
const MAX_FALLBACK_LOG_ATTEMPTS: u32 = 1000;

#[derive(Debug, Clone, Copy)]
pub struct LogRotationPolicy {
    pub max_files: usize,
    pub max_total_bytes: u64,
}

impl Default for LogRotationPolicy {
    fn default() -> Self {
        Self {
            max_files: DEFAULT_MAX_LOG_FILES,
            max_total_bytes: DEFAULT_MAX_LOG_TOTAL_BYTES,
        }
    }
}

/// Thread-safe log writer that strips ANSI CSI escape codes so log files
/// remain clean even if third-party libraries or subprocesses emit color codes.
#[derive(Clone)]
pub struct RotatingLogWriter {
    file: Arc<Mutex<File>>,
    path: Arc<PathBuf>,
}

impl RotatingLogWriter {
    pub fn path(&self) -> &Path {
        self.path.as_path()
    }
}

impl Write for RotatingLogWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut file = self
            .file
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !buf.contains(&0x1b) {
            file.write_all(buf)?;
        } else {
            let cleaned = strip_ansi_bytes(buf);
            file.write_all(&cleaned)?;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .flush()
    }
}

/// Returns `true` if `name` is the active log or a rotated Nightingale archive.
pub fn is_nightingale_log_name(name: &str) -> bool {
    name == ACTIVE_LOG_FILENAME || (name.starts_with("nightingale-") && name.ends_with(".log"))
}

/// Sums the byte size of all Nightingale log files (active + rotated) in `dir`.
pub fn total_log_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .file_name()
                .to_str()
                .is_some_and(is_nightingale_log_name)
        })
        .filter_map(|entry| entry.metadata().ok())
        .filter(|meta| meta.is_file())
        .map(|meta| meta.len())
        .sum()
}

/// Opens a new session log in `log_dir` using the default rotation policy.
pub fn open_rotating_log_file(log_dir: &Path) -> Option<RotatingLogWriter> {
    open_rotating_log_file_with_policy(log_dir, LogRotationPolicy::default(), SystemTime::now())
}

/// Opens a new session log in `log_dir` with an explicit policy and clock.
///
/// 1. Never truncates an existing non-empty `nightingale.log`: rotates it to a
///    unique timestamped archive first.
/// 2. If the directory is unwritable or cannot be created, returns `None`
///    cleanly without panicking.
/// 3. If renaming `nightingale.log` fails (e.g. held open by another process on
///    Windows), opens a distinct timestamped session file with `create_new` so
///    the existing log is never clobbered.
/// 4. Prunes oldest archived logs beyond `policy.max_files` or
///    `policy.max_total_bytes`, never deleting the active session file.
pub fn open_rotating_log_file_with_policy(
    log_dir: &Path,
    policy: LogRotationPolicy,
    now: SystemTime,
) -> Option<RotatingLogWriter> {
    fs::create_dir_all(log_dir).ok()?;

    let active_path = log_dir.join(ACTIVE_LOG_FILENAME);
    let mut target_path = active_path.clone();

    if let Ok(meta) = fs::metadata(&active_path) {
        if meta.is_file() && meta.len() > 0 {
            let stamp = format_utc_timestamp(meta.modified().unwrap_or(now));
            let archive_path = unique_archive_path(log_dir, &stamp);
            if fs::rename(&active_path, &archive_path).is_err() {
                // Another process may hold `nightingale.log`; open a separate
                // timestamped file instead of truncating the existing one.
                let fallback_stamp = format_utc_timestamp(now);
                target_path = unique_archive_path(log_dir, &fallback_stamp);
            }
        } else if meta.is_file() && meta.len() == 0 {
            let _ = fs::remove_file(&active_path);
        }
    }

    let mut file = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&target_path)
    {
        Ok(f) => f,
        Err(_) => {
            // Same-instant race or locked active path: allocate a unique file.
            let fallback_stamp = format_utc_timestamp(now);
            let mut opened = None;
            for attempt in 0..MAX_FALLBACK_LOG_ATTEMPTS {
                let candidate = if attempt == 0 {
                    unique_archive_path(log_dir, &fallback_stamp)
                } else {
                    log_dir.join(format!("nightingale-{fallback_stamp}-{attempt}.log"))
                };
                if let Ok(f) = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&candidate)
                {
                    target_path = candidate;
                    opened = Some(f);
                    break;
                }
            }
            opened?
        }
    };

    let _ = writeln!(file, "--- Nightingale log started ---");
    let _ = file.flush();

    prune_old_logs(log_dir, &target_path, policy);

    Some(RotatingLogWriter {
        file: Arc::new(Mutex::new(file)),
        path: Arc::new(target_path),
    })
}

fn unique_archive_path(log_dir: &Path, stamp: &str) -> PathBuf {
    let base = log_dir.join(format!("nightingale-{stamp}.log"));
    if !base.exists() {
        return base;
    }
    for n in 1..10_000u32 {
        let candidate = log_dir.join(format!("nightingale-{stamp}-{n}.log"));
        if !candidate.exists() {
            return candidate;
        }
    }
    log_dir.join(format!("nightingale-{stamp}-{}.log", std::process::id()))
}

fn prune_old_logs(log_dir: &Path, current_file: &Path, policy: LogRotationPolicy) {
    let Ok(entries) = fs::read_dir(log_dir) else {
        return;
    };

    let current_name = current_file.file_name();
    let current_size = fs::metadata(current_file).map(|m| m.len()).unwrap_or(0);

    // Collect all archived log files (strictly excluding the current session file).
    let mut archives: Vec<(SystemTime, String, PathBuf, u64)> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let os_name = entry.file_name();
            if current_name == Some(os_name.as_os_str()) {
                return None;
            }
            let name = os_name.to_str()?.to_owned();
            if !is_nightingale_log_name(&name) {
                return None;
            }
            let meta = entry.metadata().ok()?;
            if !meta.is_file() {
                return None;
            }
            let modified = meta.modified().unwrap_or(UNIX_EPOCH);
            Some((modified, name, entry.path(), meta.len()))
        })
        .collect();

    // Sort oldest first; tie-break lexicographically by filename (timestamped).
    archives.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let max_archives = policy.max_files.saturating_sub(1);
    let mut total_bytes: u64 =
        current_size.saturating_add(archives.iter().map(|(_, _, _, len)| *len).sum::<u64>());
    let mut remaining_archives = archives.len();

    for (_, _, path, size) in archives {
        let over_count = remaining_archives > max_archives;
        let over_size = total_bytes > policy.max_total_bytes;
        if !over_count && !over_size {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            remaining_archives = remaining_archives.saturating_sub(1);
            total_bytes = total_bytes.saturating_sub(size);
        }
    }
}

/// Formats `SystemTime` as `YYYYMMDD-HHMMSS` in UTC without external crates.
fn format_utc_timestamp(time: SystemTime) -> String {
    let secs = time
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    // Howard Hinnant's civil-from-days algorithm (Gregorian UTC).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    format!("{year:04}{m:02}{d:02}-{hour:02}{min:02}{sec:02}")
}

/// Strips ANSI CSI (`ESC [ ... <final>`) and OSC (`ESC ] ... BEL/ST`) sequences.
pub fn strip_ansi_bytes(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if input[i] == 0x1b && i + 1 < input.len() {
            match input[i + 1] {
                b'[' => {
                    // CSI: ESC [ followed by parameter/intermediate bytes until 0x40..=0x7E
                    i += 2;
                    while i < input.len() && !(0x40..=0x7e).contains(&input[i]) {
                        i += 1;
                    }
                    if i < input.len() {
                        i += 1;
                    }
                    continue;
                }
                b']' => {
                    // OSC: ESC ] until BEL (0x07) or ST (ESC \)
                    i += 2;
                    while i < input.len() {
                        if input[i] == 0x07 {
                            i += 1;
                            break;
                        }
                        if input[i] == 0x1b && i + 1 < input.len() && input[i + 1] == b'\\' {
                            i += 2;
                            break;
                        }
                        i += 1;
                    }
                    continue;
                }
                _ => {}
            }
        }
        out.push(input[i]);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn temp_log_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "nightingale-log-test-{label}-{}-{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn previous_session_log_is_rotated_not_truncated() {
        let dir = temp_log_dir("no-truncate");
        let t1 = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let t2 = UNIX_EPOCH + Duration::from_secs(1_700_000_060);

        {
            let mut w1 = open_rotating_log_file_with_policy(&dir, LogRotationPolicy::default(), t1)
                .expect("open session 1");
            writeln!(w1, "session-one-line").expect("write session 1");
            w1.flush().expect("flush session 1");
        }

        {
            let mut w2 = open_rotating_log_file_with_policy(&dir, LogRotationPolicy::default(), t2)
                .expect("open session 2");
            writeln!(w2, "session-two-line").expect("write session 2");
            w2.flush().expect("flush session 2");
        }

        let active = fs::read_to_string(dir.join(ACTIVE_LOG_FILENAME)).expect("read active");
        assert!(active.contains("session-two-line"));
        assert!(!active.contains("session-one-line"));

        let archives: Vec<PathBuf> = fs::read_dir(&dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("nightingale-") && n.ends_with(".log"))
            })
            .collect();
        assert_eq!(archives.len(), 1);
        let archived = fs::read_to_string(&archives[0]).expect("read archive");
        assert!(archived.contains("session-one-line"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn same_second_launches_do_not_clobber_archives() {
        let dir = temp_log_dir("same-sec");
        let fixed_time = UNIX_EPOCH + Duration::from_secs(1_700_000_123);

        for idx in 1..=4 {
            let mut w =
                open_rotating_log_file_with_policy(&dir, LogRotationPolicy::default(), fixed_time)
                    .expect("open session");
            writeln!(w, "launch-{idx}").expect("write");
            w.flush().expect("flush");
        }

        let mut contents = Vec::new();
        for entry in fs::read_dir(&dir).expect("read dir").filter_map(Result::ok) {
            contents.push(fs::read_to_string(entry.path()).expect("read file"));
        }
        assert_eq!(contents.len(), 4);
        for idx in 1..=4 {
            assert!(
                contents
                    .iter()
                    .any(|c| c.contains(&format!("launch-{idx}"))),
                "missing launch-{idx}"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prunes_oldest_files_beyond_retention_count_and_keeps_current() {
        let dir = temp_log_dir("count-cap");
        let policy = LogRotationPolicy {
            max_files: 3,
            max_total_bytes: 10 * 1024 * 1024,
        };

        // Pre-populate 4 archived files with distinct timestamps in name & mtime.
        for i in 1..=4u64 {
            let p = dir.join(format!("nightingale-20260101-00000{i}.log"));
            fs::write(&p, format!("old-{i}\n")).expect("write old archive");
            std::thread::sleep(Duration::from_millis(15));
        }

        let now = UNIX_EPOCH + Duration::from_secs(1_700_001_000);
        let mut w = open_rotating_log_file_with_policy(&dir, policy, now).expect("open");
        writeln!(w, "current-session").expect("write");
        w.flush().expect("flush");

        let mut names: Vec<String> = fs::read_dir(&dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        names.sort();

        // Keep 2 newest archives (03, 04) + active nightingale.log = 3 total.
        assert_eq!(
            names,
            vec![
                "nightingale-20260101-000003.log",
                "nightingale-20260101-000004.log",
                "nightingale.log",
            ]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prunes_oldest_files_beyond_total_size_cap_without_deleting_current() {
        let dir = temp_log_dir("size-cap");
        let policy = LogRotationPolicy {
            max_files: 20,
            max_total_bytes: 250,
        };

        for i in 1..=4u64 {
            let p = dir.join(format!("nightingale-20260101-00000{i}.log"));
            fs::write(&p, "x".repeat(100)).expect("write 100B archive");
            std::thread::sleep(Duration::from_millis(15));
        }

        let now = UNIX_EPOCH + Duration::from_secs(1_700_001_000);
        let w = open_rotating_log_file_with_policy(&dir, policy, now).expect("open");
        assert!(w.path().exists(), "current session file must remain");

        // Header is ~32 bytes; 2 archives (200 bytes) + 32 bytes <= 250 bytes.
        let total = total_log_bytes(&dir);
        assert!(
            total <= policy.max_total_bytes,
            "total bytes {total} exceeded cap {}",
            policy.max_total_bytes
        );
        assert!(dir.join(ACTIVE_LOG_FILENAME).exists());
        assert!(!dir.join("nightingale-20260101-000001.log").exists());
        assert!(!dir.join("nightingale-20260101-000002.log").exists());
        assert!(dir.join("nightingale-20260101-000004.log").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unwritable_directory_returns_none_gracefully() {
        let dir = temp_log_dir("unwritable");
        // Passing a path whose parent is a regular file fails create_dir_all on all platforms.
        let blocker = dir.join("not-a-dir");
        fs::write(&blocker, "block").expect("write blocker file");
        let bad_dir = blocker.join("nested");

        let result = open_rotating_log_file(&bad_dir);
        assert!(result.is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn strip_ansi_removes_escape_codes() {
        let raw = b"\x1b[32mINFO\x1b[0m hello \x1b[1;31mworld\x1b[0m\n";
        let cleaned = strip_ansi_bytes(raw);
        assert_eq!(cleaned, b"INFO hello world\n");
    }
}
