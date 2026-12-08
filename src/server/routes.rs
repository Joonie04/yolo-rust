//! REST 处理器：静态前端、单图上传、热更、状态查询。

use std::sync::mpsc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{Html, IntoResponse};
use serde::Deserialize;
use serde_json::{Value, json};
use ultralytics_inference::SourceMeta;

use crate::config::SourceConfig;
use crate::source::resolve_source;

use super::worker::{Command, WorkerReply};
use super::{AppState, ServiceState, build_inference_config};

type HttpError = (StatusCode, String);

/// 首页（内嵌单文件前端）。
pub async fn index() -> Html<&'static str> {
    Html(include_str!("frontend/index.html"))
}

/// 内置示例图（`data/bus.jpg`，编译期内嵌，不依赖工作目录）。
const SAMPLE_IMAGE: &[u8] = include_bytes!("../../data/bus.jpg");
/// 内置示例视频（`data/sample.mp4`，编译期内嵌）。
const SAMPLE_VIDEO: &[u8] = include_bytes!("../../data/sample.mp4");

/// 示例图片字节。
pub async fn sample_image() -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "image/jpeg")], SAMPLE_IMAGE)
}

/// 示例视频字节（浏览器本地播放，不需要 `--features video`）。
pub async fn sample_video() -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "video/mp4")], SAMPLE_VIDEO)
}

/// 上传单张图：返回检测结果 JSON（含 `track_id`，若开启追踪）。
pub async fn upload(State(state): State<AppState>, body: Bytes) -> Result<Json<Value>, HttpError> {
    let img = image::load_from_memory(&body)
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("图片解码失败: {e}")))?;

    let (tx, rx) = mpsc::channel();
    state
        .worker
        .send(Command::ProcessImage {
            image: img,
            reply: tx,
        })
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    match rx.recv() {
        Ok(WorkerReply::Results {
            task,
            results,
            annotated,
        }) => {
            let meta = SourceMeta::default();
            let items: Vec<Value> = results
                .iter()
                .map(|r| crate::output::result_to_json(r, &task, &meta))
                .collect();
            let annotated_b64 = annotated.map(|bytes| {
                base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &bytes)
            });
            Ok(Json(
                json!({ "task": task, "results": items, "annotated": annotated_b64 }),
            ))
        }
        Ok(WorkerReply::Error(e)) => Err((StatusCode::INTERNAL_SERVER_ERROR, e)),
        Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string())),
    }
}

/// 热更模型/参数的请求体。
#[derive(Deserialize)]
pub struct ConfigRequest {
    model: Option<String>,
    device: Option<String>,
    conf: Option<f32>,
    iou: Option<f32>,
    track: Option<bool>,
}

/// 热更模型/参数：合并进共享状态并通知 worker 重载模型。
///
/// 会**等到模型真正加载完成**才返回，前端因此能给出确定的「加载中 / 已就绪 / 失败」反馈。
pub async fn update_config(
    State(state): State<AppState>,
    Json(req): Json<ConfigRequest>,
) -> Result<Json<ServiceState>, HttpError> {
    // 保存上一份已生效状态：加载失败时回滚，避免状态与 worker 里真实在跑的模型不一致。
    let prev = state.state.lock().unwrap().clone();

    let snapshot = {
        let mut cur = state.state.lock().unwrap();
        if let Some(m) = req.model {
            cur.model = Some(m);
        }
        if let Some(d) = req.device {
            cur.device = d;
        }
        if let Some(c) = req.conf {
            cur.conf = c;
        }
        if let Some(i) = req.iou {
            cur.iou = i;
        }
        if let Some(t) = req.track {
            cur.track = t;
        }
        cur.loading = true;
        cur.error = None;
        cur.clone()
    };

    // 失败：回滚到上一份已生效状态，只留下错误信息。
    let fail = |state: &AppState, code: StatusCode, msg: String| {
        let mut cur = state.state.lock().unwrap();
        *cur = prev.clone();
        cur.loading = false;
        cur.error = Some(msg.clone());
        (code, msg)
    };

    let model = snapshot.model.clone().unwrap_or_default();
    if model.is_empty() {
        return Err(fail(
            &state,
            StatusCode::BAD_REQUEST,
            "缺少 model".to_string(),
        ));
    }

    let config = match build_inference_config(&snapshot.device, snapshot.conf, snapshot.iou) {
        Ok(c) => c,
        Err(e) => {
            return Err(fail(&state, StatusCode::BAD_REQUEST, e.to_string()));
        }
    };

    let (reply_tx, reply_rx) = mpsc::channel();
    if let Err(e) = state.worker.send(Command::LoadModel {
        path: model,
        config,
        track: snapshot.track,
        reply: Some(reply_tx),
    }) {
        return Err(fail(
            &state,
            StatusCode::INTERNAL_SERVER_ERROR,
            e.to_string(),
        ));
    }

    // worker 在独立线程里同步加载模型；这里用 spawn_blocking 等它的结果，避免阻塞 tokio 线程。
    let loaded = tokio::task::spawn_blocking(move || reply_rx.recv())
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let mut cur = state.state.lock().unwrap();
    cur.loading = false;
    match loaded {
        Ok(Ok(info)) => {
            cur.provider = Some(info.provider);
            cur.task = Some(info.task);
            cur.error = None;
            Ok(Json(cur.clone()))
        }
        Ok(Err(e)) => {
            *cur = prev.clone();
            cur.loading = false;
            cur.error = Some(e.clone());
            Err((StatusCode::INTERNAL_SERVER_ERROR, e))
        }
        Err(_) => {
            let msg = "worker 无响应".to_string();
            *cur = prev.clone();
            cur.loading = false;
            cur.error = Some(msg.clone());
            Err((StatusCode::INTERNAL_SERVER_ERROR, msg))
        }
    }
}

/// 查询当前服务状态（含编译进的后端列表）。
pub async fn status(State(state): State<AppState>) -> Json<Value> {
    let cur = state.state.lock().unwrap().clone();
    let mut obj = serde_json::to_value(&cur).unwrap_or(Value::Null);
    obj["backends"] = json!(super::available_backends());
    Json(obj)
}

/// 列出 `models/` 目录下的可用 `.onnx` 模型（相对路径，正斜杠）。
pub async fn models() -> Json<Value> {
    let mut list = Vec::new();
    collect_onnx(std::path::Path::new("models"), &mut list);
    list.sort();
    Json(json!({ "models": list }))
}

/// 递归收集 `dir` 下的 `.onnx` 相对路径。
fn collect_onnx(dir: &std::path::Path, out: &mut Vec<String>) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_onnx(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("onnx") {
                out.push(path.to_string_lossy().replace('\\', "/"));
            }
        }
    }
}

/// 开始流式推理的请求体。
#[derive(Deserialize)]
pub struct StreamRequest {
    /// 流类型：`video` / `webcam` / `stream`。
    #[serde(rename = "type")]
    source_type: String,
    /// 视频路径 / 摄像头索引 / 流地址。
    path: String,
}

/// 开始流式推理（结果经 `/ws` 推送）。
pub async fn start_stream(
    State(state): State<AppState>,
    Json(req): Json<StreamRequest>,
) -> Result<StatusCode, HttpError> {
    // 视频/摄像头/流依赖 FFmpeg（`video` feature）；未启用时提前给出明确提示。
    if matches!(req.source_type.as_str(), "video" | "webcam" | "stream") && !cfg!(feature = "video")
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "视频/流输入需要 --features video（当前构建未启用该 feature）".to_string(),
        ));
    }

    let config = SourceConfig {
        source_type: req.source_type,
        path: req.path,
        stride: None,
        max_frames: None,
    };
    let source = resolve_source(&config).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    state
        .worker
        .send(Command::StartStream { source })
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(StatusCode::OK)
}

/// 停止流式推理。
pub async fn stop_stream(State(state): State<AppState>) -> StatusCode {
    let _ = state.worker.send(Command::StopStream);
    StatusCode::OK
}
