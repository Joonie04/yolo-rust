//! 本地 web 推理服务（axum）：上传图/视频、cam 实时、热更模型/参数。

mod routes;
mod worker;
mod ws;

use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::routing::{get, post};
use serde::Serialize;
use tokio::sync::broadcast;

use crate::config::InferenceSettings;
use crate::error::Result;
use ultralytics_inference::InferenceConfig;

use worker::StreamFrame;

/// 当前服务状态（供 `/api/status` 与前端读取；非推理线程持有的真实模型）。
#[derive(Debug, Clone, Serialize)]
pub struct ServiceState {
    pub model: Option<String>,
    pub device: String,
    pub conf: f32,
    pub iou: f32,
    pub track: bool,
    /// 模型正在加载（DirectML/CUDA 首次加载可能要几秒）。
    pub loading: bool,
    /// 加载成功后的执行后端（如 `CPUExecutionProvider`）。
    pub provider: Option<String>,
    /// 加载成功后模型声明的任务（如 `detect`）。
    pub task: Option<String>,
    /// 最近一次加载失败的原因。
    pub error: Option<String>,
}

impl Default for ServiceState {
    fn default() -> Self {
        Self {
            model: None,
            device: "cpu".to_string(),
            conf: 0.25,
            iou: 0.7,
            track: false,
            loading: false,
            provider: None,
            task: None,
            error: None,
        }
    }
}

/// 共享给各 handler 的状态。
#[derive(Clone)]
pub struct AppState {
    pub worker: Sender<worker::Command>,
    pub state: Arc<Mutex<ServiceState>>,
    pub stream_tx: broadcast::Sender<StreamFrame>,
}

/// 启动服务（阻塞直至 Ctrl+C）。
pub async fn run(
    host: &str,
    port: u16,
    initial_model: Option<String>,
    track: bool,
    device: String,
) -> Result<()> {
    let (stream_tx, _) = broadcast::channel(16);
    let (worker_tx, worker_handle) = worker::spawn(stream_tx.clone());

    let state = Arc::new(Mutex::new(ServiceState {
        model: initial_model.clone(),
        device: device.clone(),
        track,
        loading: initial_model.is_some(),
        ..Default::default()
    }));

    // 预加载初始模型（若有）：服务不等加载完成即可响应页面，状态里用 `loading` 表示进度。
    if let Some(path) = &initial_model {
        let config = build_inference_config(&device, 0.25, 0.7)?;
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        let _ = worker_tx.send(worker::Command::LoadModel {
            path: path.clone(),
            config,
            track,
            reply: Some(reply_tx),
        });
        let st = state.clone();
        tokio::task::spawn_blocking(move || {
            if let Ok(res) = reply_rx.recv() {
                let mut s = st.lock().unwrap();
                s.loading = false;
                match res {
                    Ok(info) => {
                        s.provider = Some(info.provider);
                        s.task = Some(info.task);
                        s.error = None;
                    }
                    Err(e) => s.error = Some(e),
                }
            }
        });
    }

    let app = Router::new()
        .route("/", get(routes::index))
        // 上传大图/视频帧放宽到 50MB（axum 默认 2MB，大图会 413）。
        .route(
            "/api/upload",
            post(routes::upload).layer(axum::extract::DefaultBodyLimit::max(50 * 1024 * 1024)),
        )
        .route("/api/config", post(routes::update_config))
        .route("/api/status", get(routes::status))
        .route("/api/models", get(routes::models))
        .route("/api/sample/image", get(routes::sample_image))
        .route("/api/sample/video", get(routes::sample_video))
        .route("/api/stream/start", post(routes::start_stream))
        .route("/api/stream/stop", post(routes::stop_stream))
        .route("/ws", get(ws::handler))
        .with_state(AppState {
            worker: worker_tx.clone(),
            state,
            stream_tx,
        });

    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    // 绑定 0.0.0.0 时给浏览器一个可点的地址（Docker 日志更友好）。
    let shown = if host == "0.0.0.0" || host == "::" {
        "127.0.0.1"
    } else {
        host
    };
    println!("服务已启动: http://{shown}:{port}");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    let _ = worker_tx.send(worker::Command::Shutdown);
    let _ = worker_handle.join();
    Ok(())
}

/// 监听 Ctrl+C 作为优雅退出信号。
async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    println!("\n收到退出信号，正在关闭...");
}

/// 把 (device, conf, iou) 组装成底层库的 `InferenceConfig`（复用配置层映射逻辑）。
fn build_inference_config(device: &str, conf: f32, iou: f32) -> Result<InferenceConfig> {
    InferenceSettings {
        device: Some(device.to_string()),
        conf: Some(conf),
        iou: Some(iou),
        ..Default::default()
    }
    .to_inference_config()
}

/// 当前二进制编译进了哪些执行后端（由 feature 决定，编译期）。
pub fn available_backends() -> Vec<&'static str> {
    let mut list = vec!["cpu"];
    if cfg!(feature = "directml") {
        list.push("directml:0");
    }
    if cfg!(feature = "cuda") {
        list.push("cuda:0");
    }
    if cfg!(feature = "tensorrt") {
        list.push("tensorrt:0");
    }
    if cfg!(feature = "openvino") {
        list.push("openvino:0");
    }
    if cfg!(feature = "coreml") {
        list.push("coreml:0");
    }
    list
}
