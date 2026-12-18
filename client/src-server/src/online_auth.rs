use app_core::online_auth::{PlatformAuthRecord, MAX_COOKIE_FILE_BYTES};
use app_core::OnlineVideoPlatform;
use axum::extract::Multipart;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;

use crate::upload_util::{read_small_text, require_allowed_origin};

const MAX_TEXT_FIELD_BYTES: usize = 128;

pub(crate) struct CookieUploadError(StatusCode, String);

impl CookieUploadError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, message.into())
    }

    fn internal(message: impl Into<String>) -> Self {
        Self(StatusCode::INTERNAL_SERVER_ERROR, message.into())
    }
}

impl IntoResponse for CookieUploadError {
    fn into_response(self) -> Response {
        (self.0, self.1).into_response()
    }
}

fn parse_platform(raw: &str) -> Result<OnlineVideoPlatform, CookieUploadError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "youtube" => Ok(OnlineVideoPlatform::YouTube),
        "bilibili" => Ok(OnlineVideoPlatform::Bilibili),
        _ => Err(CookieUploadError::bad_request(
            "platform must be 'youtube' or 'bilibili'",
        )),
    }
}

pub(crate) async fn handle_cookie_upload(
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Result<Json<PlatformAuthRecord>, CookieUploadError> {
    require_allowed_origin(&headers, "cross-origin cookie uploads are not allowed")
        .map_err(CookieUploadError::bad_request)?;

    let mut platform: Option<OnlineVideoPlatform> = None;
    let mut file_bytes: Option<Vec<u8>> = None;

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|error| CookieUploadError::bad_request(format!("invalid upload: {error}")))?
    {
        match field.name() {
            Some("platform") => {
                let raw = read_small_text(field, MAX_TEXT_FIELD_BYTES)
                    .await
                    .map_err(CookieUploadError::bad_request)?;
                platform = Some(parse_platform(&raw)?);
            }
            Some("file") => {
                if file_bytes.is_some() {
                    return Err(CookieUploadError::bad_request(
                        "upload must contain one cookies file",
                    ));
                }
                let mut buf = Vec::new();
                while let Some(chunk) = field.chunk().await.map_err(|error| {
                    CookieUploadError::bad_request(format!("invalid upload data: {error}"))
                })? {
                    if buf.len().saturating_add(chunk.len()) > MAX_COOKIE_FILE_BYTES {
                        return Err(CookieUploadError::bad_request(
                            "cookies file exceeds maximum allowed size (2 MiB)",
                        ));
                    }
                    buf.extend_from_slice(&chunk);
                }
                file_bytes = Some(buf);
            }
            _ => {}
        }
    }

    let platform = platform.ok_or_else(|| {
        CookieUploadError::bad_request("platform field ('youtube' or 'bilibili') is required")
    })?;
    let bytes =
        file_bytes.ok_or_else(|| CookieUploadError::bad_request("cookies file is required"))?;
    let content = String::from_utf8(bytes)
        .map_err(|_| CookieUploadError::bad_request("cookies file must be valid UTF-8 text"))?;

    let record = tokio::task::spawn_blocking(move || {
        app_core::online_auth::import_cookies_text(platform, &content)
    })
    .await
    .map_err(|error| CookieUploadError::internal(format!("cookie import task failed: {error}")))?
    .map_err(|error| CookieUploadError::bad_request(format!("[{}] {error}", error.code())))?;

    Ok(Json(record))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::header;
    use axum::http::HeaderValue;

    #[test]
    fn cookies_allow_same_origin_and_lan_reject_cross_origin() {
        for (origin, host, allowed) in [
            ("https://example.test", "example.test", true),
            ("http://localhost:8080", "localhost:8080", true),
            ("http://192.168.1.2:8080", "192.168.1.2:8080", true),
            ("https://other.test", "example.test", false),
        ] {
            let mut headers = HeaderMap::new();
            let Ok(origin_val) = HeaderValue::from_str(origin) else {
                panic!("valid origin header");
            };
            let Ok(host_val) = HeaderValue::from_str(host) else {
                panic!("valid host header");
            };
            headers.insert(header::ORIGIN, origin_val);
            headers.insert(header::HOST, host_val);
            assert_eq!(
                require_allowed_origin(&headers, "cross-origin cookie uploads are not allowed")
                    .is_ok(),
                allowed,
                "origin={origin} host={host}"
            );
        }
    }
}
