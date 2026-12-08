//! WebSocket：把 worker 广播的流式帧转发给浏览器。

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::Response;

use super::AppState;

/// WS 升级入口。每帧以二进制消息下发：`[4 字节 LE JSON 长度][JSON][JPEG]`。
pub async fn handler(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_socket(socket, state))
}

async fn handle_socket(mut socket: WebSocket, state: AppState) {
    let mut rx = state.stream_tx.subscribe();
    while let Ok(frame) = rx.recv().await {
        let Ok(json) = serde_json::to_vec(&frame.result) else {
            continue;
        };
        let mut payload = Vec::with_capacity(4 + json.len() + frame.jpeg.len());
        payload.extend_from_slice(&(json.len() as u32).to_le_bytes());
        payload.extend_from_slice(&json);
        payload.extend_from_slice(&frame.jpeg);
        if socket.send(Message::Binary(payload.into())).await.is_err() {
            break; // 浏览器断开
        }
    }
}
