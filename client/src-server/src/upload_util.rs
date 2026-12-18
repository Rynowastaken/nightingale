use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::multipart::Field;
use axum::http::{header, HeaderMap};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// RAII temporary upload file in `std::env::temp_dir()` using a 128-bit
/// CSPRNG filename. Automatically removed on drop.
pub(crate) struct TemporaryUploadFile {
    pub(crate) path: PathBuf,
}

impl TemporaryUploadFile {
    pub(crate) fn new(prefix: &str) -> Self {
        Self {
            path: std::env::temp_dir().join(format!("{prefix}-{:032x}.upload", csprng_u128())),
        }
    }
}

impl Drop for TemporaryUploadFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub(crate) fn csprng_u128() -> u128 {
    let mut bytes = [0u8; 16];
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        if file.read_exact(&mut bytes).is_ok() {
            return u128::from_be_bytes(bytes);
        }
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let seq = u128::from(TEMP_COUNTER.fetch_add(1, Ordering::Relaxed));
    let mut h1 = RandomState::new().build_hasher();
    h1.write_u128(nanos ^ seq);
    let mut h2 = RandomState::new().build_hasher();
    h2.write_u32(std::process::id());
    h2.write_u128(seq.rotate_left(37));
    ((u128::from(h1.finish()) << 64) | u128::from(h2.finish())) ^ nanos
}

/// Validates that an upload request carries an allowed `Origin` matching the
/// request `Host`.
pub(crate) fn require_allowed_origin(
    headers: &HeaderMap,
    cross_origin_error: &'static str,
) -> Result<(), String> {
    let origin = headers
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| "upload requires a same-origin request".to_string())?;
    let host = headers
        .get(header::HOST)
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| "upload request is missing Host".to_string())?;
    if !crate::cors::is_origin_allowed_for_request(origin, Some(host)) {
        return Err(cross_origin_error.to_string());
    }
    Ok(())
}

/// Reads a bounded UTF-8 multipart text field using overflow-safe length checks.
pub(crate) async fn read_small_text(
    mut field: Field<'_>,
    max_bytes: usize,
) -> Result<String, String> {
    let mut bytes = Vec::new();
    while let Some(chunk) = field
        .chunk()
        .await
        .map_err(|error| format!("invalid form field: {error}"))?
    {
        if bytes.len().saturating_add(chunk.len()) > max_bytes {
            return Err("form field is too long".to_string());
        }
        bytes.extend_from_slice(&chunk);
    }
    String::from_utf8(bytes).map_err(|_| "form field must be UTF-8".to_string())
}
