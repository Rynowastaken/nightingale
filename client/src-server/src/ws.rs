use std::sync::atomic::{AtomicU64, Ordering};

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    response::IntoResponse,
    Extension,
};
use futures_util::{sink::SinkExt, stream::StreamExt};

use crate::state::AppState;

static NEXT_CLIENT_ID: AtomicU64 = AtomicU64::new(1);

fn next_client_id() -> u64 {
    NEXT_CLIENT_ID.fetch_add(1, Ordering::Relaxed)
}

pub(crate) async fn handle_upgrade(
    State(state): State<AppState>,
    Extension(principal): Extension<crate::remote::Principal>,
    upgrade: WebSocketUpgrade,
) -> impl IntoResponse {
    upgrade.on_upgrade(move |socket| run(state, socket, principal))
}

async fn run(state: AppState, socket: WebSocket, principal: crate::remote::Principal) {
    let guest = principal.role == crate::remote::RoomRole::Guest;
    let client_id = next_client_id();
    tracing::debug!(%client_id, "ws connected");

    let (mut sender, mut receiver) = socket.split();
    let mut events = state.events.subscribe();

    let outbound = {
        let auth = state.auth.clone();
        let principal = principal.clone();
        async move {
            loop {
                match events.recv().await {
                    Ok(envelope) => {
                        if !auth.valid(&principal) {
                            break;
                        }
                        if guest
                            && !matches!(
                                envelope.r#type.as_str(),
                                "playback-queue-changed"
                                    | "playback-status-changed"
                                    | "playback-progress-changed"
                            )
                        {
                            continue;
                        }
                        let Ok(text) = serde_json::to_string(&envelope) else {
                            continue;
                        };
                        if sender.send(Message::Text(text)).await.is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                        // Slow consumer: drop the backlog and keep the socket
                        // alive rather than disconnecting.
                        tracing::warn!(%client_id, %skipped, "ws lagged behind broadcast");
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
        }
    };

    let inbound = {
        let state = state.clone();
        async move {
            while let Some(msg) = receiver.next().await {
                let Ok(msg) = msg else { break };
                if !state.auth.valid(&principal) {
                    break;
                }
                if let Message::Close(_) = msg {
                    break;
                }
            }
        }
    };

    tokio::select! {
        _ = outbound => {},
        _ = inbound => {},
    }

    tracing::debug!(%client_id, "ws disconnected");
}
