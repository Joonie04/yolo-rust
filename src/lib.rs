//! 基于 `ultralytics-inference` 的配置驱动 YOLO 推理项目。

mod bench;
mod config;
mod engine;
mod error;
mod eval;
mod output;
mod server;
mod source;
pub mod tracking;

pub use config::{AppConfig, BenchConfig, EvalConfig};
pub use error::{AppError, Result};

use config::{
    InferenceSettings, LoggingConfig, ModelConfig, OutputConfig, SourceConfig, TrackSettings,
};
use std::path::Path;

/// 入口：加载配置并执行推理。
pub fn run(config_path: impl AsRef<Path>) -> Result<()> {
    let config = AppConfig::load(config_path)?;
    engine::InferenceEngine::run(&config)
}

/// 入口：加载基准配置并跑工程基准，输出 `bench_report.json`。
pub fn bench(config_path: impl AsRef<Path>) -> Result<()> {
    let config = BenchConfig::load(config_path)?;
    bench::run_bench(&config)
}

/// 入口：加载评估配置并算 detect mAP，输出 `eval_report.json`。
pub fn eval(config_path: impl AsRef<Path>) -> Result<()> {
    let config = EvalConfig::load(config_path)?;
    eval::run_eval(&config)
}

/// `yolo-rust serve` 的启动参数。
#[derive(Debug, Clone)]
pub struct ServeOptions {
    /// 初始模型路径（可选，不给则等浏览器选择）。
    pub model: Option<String>,
    /// 监听地址（默认 `127.0.0.1`）。
    pub host: String,
    /// 监听端口（默认 `8000`）。
    pub port: u16,
    /// 是否默认开启 ByteTrack 追踪。
    pub track: bool,
    /// 初始设备（默认 `cpu`；如 `directml:0` / `cuda:0`，需对应 feature 编译）。
    pub device: Option<String>,
    /// 演示模式：自动选模型（优先本地 `models/det/yolo26n.onnx`，否则自动下载）、默认开追踪。
    pub demo: bool,
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self {
            model: None,
            host: "127.0.0.1".to_string(),
            port: 8000,
            track: false,
            device: None,
            demo: false,
        }
    }
}

/// 入口：启动本地 web 推理服务（阻塞直至 Ctrl+C）。
pub fn serve(opts: &ServeOptions) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;
    let device = opts.device.clone().unwrap_or_else(|| "cpu".to_string());
    let mut model = opts.model.clone();
    let track = opts.track || opts.demo;

    if opts.demo {
        if model.is_none() {
            let local = "models/det/yolo26n.onnx";
            model = Some(if Path::new(local).exists() {
                local.to_string()
            } else {
                eprintln!("[demo] 未找到 {local}，将自动下载 yolo26n.onnx（约 10MB）");
                "yolo26n.onnx".to_string()
            });
        }
        let shown = if opts.host == "0.0.0.0" || opts.host == "::" {
            "127.0.0.1"
        } else {
            opts.host.as_str()
        };
        println!(
            "演示模式：打开 http://{shown}:{} 后点击「示例视频」",
            opts.port
        );
    }

    rt.block_on(server::run(&opts.host, opts.port, model, track, device))
}

/// 一键单图推理的参数（`yolo-rust --model <x.onnx> --image <y.jpg>`）。
///
/// 与配置文件里的 `[model]` / `[source]` / `[inference]` 等价，只是免去写 TOML：
/// 覆盖「陌生人 10 分钟跑通自己一张图」的最小场景。
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// ONNX 模型路径（也接受库可识别的模型名，自动下载）。
    pub model: String,
    /// 输入图片路径。
    pub image: String,
    /// 设备字符串：`cpu`（默认）/ `cuda:0` / `directml:0`。
    pub device: String,
    /// 置信度阈值（`None` = 库默认）。
    pub conf: Option<f32>,
    /// NMS IoU 阈值（`None` = 库默认）。
    pub iou: Option<f32>,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            model: String::new(),
            image: String::new(),
            device: "cpu".to_string(),
            conf: None,
            iou: None,
        }
    }
}

/// 入口：一键单图推理（不写配置文件，等价于 `config.toml` 的 `image` 场景）。
pub fn run_one(opts: &RunOptions) -> Result<()> {
    let config = AppConfig {
        model: ModelConfig {
            path: opts.model.clone(),
        },
        source: SourceConfig {
            source_type: "image".to_string(),
            path: opts.image.clone(),
            stride: None,
            max_frames: None,
        },
        inference: InferenceSettings {
            device: Some(opts.device.clone()),
            conf: opts.conf,
            iou: opts.iou,
            ..Default::default()
        },
        output: OutputConfig::default(),
        logging: LoggingConfig::default(),
        track: TrackSettings::default(),
    };
    engine::InferenceEngine::run(&config)
}
