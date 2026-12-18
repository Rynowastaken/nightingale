use app_core::AppConfig;
use axum::extract::{Multipart, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use tokio::io::AsyncWriteExt;

use crate::state::AppState;
use crate::upload_util::{read_small_text, require_allowed_origin, TemporaryUploadFile};

const MAX_TEXT_FIELD_BYTES: usize = 1024;

pub(crate) struct UploadError(StatusCode, String);

impl UploadError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, message.into())
    }

    fn internal(message: impl Into<String>) -> Self {
        Self(StatusCode::INTERNAL_SERVER_ERROR, message.into())
    }
}

impl IntoResponse for UploadError {
    fn into_response(self) -> Response {
        (self.0, self.1).into_response()
    }
}

pub(crate) async fn handle_upload(
    headers: HeaderMap,
    multipart: Multipart,
) -> Result<Json<AppConfig>, UploadError> {
    let (upload, original_name, name) = read_upload(headers, multipart, false).await?;
    let config = tokio::task::spawn_blocking(move || {
        app_core::import_custom_background_file(upload.path.clone(), original_name, name)
    })
    .await
    .map_err(|e| UploadError::internal(e.to_string()))?
    .map_err(UploadError::bad_request)?;
    Ok(Json(config))
}

pub(crate) async fn handle_remote_upload(
    State(state): State<AppState>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Result<Json<serde_json::Value>, UploadError> {
    let (upload, original_name, name) = read_upload(headers, multipart, true).await?;
    tokio::task::spawn_blocking(move || {
        app_core::replace_temporary_background(upload.path.clone(), original_name, name)
    })
    .await
    .map_err(|e| UploadError::internal(e.to_string()))?
    .map_err(UploadError::bad_request)?;
    app_api::notify_temporary_background_changed(&state.commands);
    let result = app_api::dispatch(
        state.commands,
        "load_remote_backgrounds",
        serde_json::Value::Null,
    )
    .await
    .map_err(|e| UploadError::bad_request(e.to_string()))?;
    Ok(Json(result))
}

async fn read_upload(
    headers: HeaderMap,
    mut multipart: Multipart,
    remote: bool,
) -> Result<(TemporaryUploadFile, String, String), UploadError> {
    require_allowed_origin(&headers, "cross-origin background uploads are not allowed")
        .map_err(UploadError::bad_request)?;

    let mut name = None;
    let mut original_name = None;
    let mut temporary = None;

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|error| UploadError::bad_request(format!("invalid upload: {error}")))?
    {
        match field.name() {
            Some("name") => {
                name = Some(
                    read_small_text(field, MAX_TEXT_FIELD_BYTES)
                        .await
                        .map_err(UploadError::bad_request)?,
                )
            }
            Some("file") => {
                if temporary.is_some() {
                    return Err(UploadError::bad_request("upload must contain one file"));
                }
                let file_name = field
                    .file_name()
                    .map(str::to_string)
                    .ok_or_else(|| UploadError::bad_request("uploaded file needs a name"))?;
                let kind = app_core::custom_background_kind_for_name(&file_name)
                    .map_err(UploadError::bad_request)?;
                if remote && kind == app_core::CustomBackgroundKind::Shader {
                    return Err(UploadError::bad_request(
                        "remote uploads must be images or videos",
                    ));
                }
                let file_limit = app_core::custom_background_max_bytes(kind);
                let upload = TemporaryUploadFile::new("nightingale-background");
                let mut output = tokio::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&upload.path)
                    .await
                    .map_err(|error| {
                        UploadError::internal(format!("failed creating upload: {error}"))
                    })?;
                let mut size = 0_u64;
                while let Some(chunk) = field.chunk().await.map_err(|error| {
                    UploadError::bad_request(format!("invalid upload data: {error}"))
                })? {
                    size = size.saturating_add(chunk.len() as u64);
                    if size > file_limit {
                        return Err(UploadError::bad_request(
                            "background upload exceeds the limit for its type",
                        ));
                    }
                    output.write_all(&chunk).await.map_err(|error| {
                        UploadError::internal(format!("failed writing upload: {error}"))
                    })?;
                }
                output.flush().await.map_err(|error| {
                    UploadError::internal(format!("failed finishing upload: {error}"))
                })?;
                original_name = Some(file_name);
                temporary = Some(upload);
            }
            _ => {}
        }
    }

    let upload = temporary.ok_or_else(|| UploadError::bad_request("upload file is required"))?;
    let original_name =
        original_name.ok_or_else(|| UploadError::bad_request("uploaded file needs a name"))?;
    let name = name.ok_or_else(|| UploadError::bad_request("background name is required"))?;
    Ok((upload, original_name, name))
}
