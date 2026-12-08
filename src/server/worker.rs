//! 推理 worker 线程：独占 `YOLOModel` + `ByteTracker`，通过命令通道接收请求。
//!
//! 模型必须在单一线程上加载与推理（ORT 的 CUDA graph / IoBinding 有线程亲和），
//! 因此 worker 在自己的线程内加载模型、绝不把已加载的模型搬出线程。流式模式在
//! 本线程内逐帧读源 → 推理 → 追踪 → 广播。

use std::sync::mpsc::{Receiver, Sender};

use image::DynamicImage;
use serde_json::Value;
use ultralytics_inference::{InferenceConfig, Results, Source, SourceIterator, YOLOModel};

use crate::output::result_to_json;
use crate::tracking::{ByteTracker, TrackParams, track_boxes};

/// 单帧流式结果（JPEG 帧 + 该帧的检测 JSON）。
#[derive(Clone)]
pub struct StreamFrame {
    pub jpeg: Vec<u8>,
    pub result: Value,
}

/// 模型加载成功后的信息（执行后端 + 模型声明的任务类型）。
pub struct LoadInfo {
    pub provider: String,
    pub task: String,
}

/// 发送给 worker 的命令。
pub enum Command {
    /// 加载（或热切换）模型。`reply` 用于让 HTTP 侧等到加载真正完成再返回。
    LoadModel {
        path: String,
        config: InferenceConfig,
        track: bool,
        reply: Option<Sender<std::result::Result<LoadInfo, String>>>,
    },
    /// 单张图推理（同步返回结果）。
    ProcessImage {
        image: DynamicImage,
        reply: Sender<WorkerReply>,
    },
    /// 开始流式推理（视频 / 摄像头 / 流）。
    StartStream {
        source: Source,
    },
    /// 停止流式推理。
    StopStream,
    Shutdown,
}

/// worker 对单张图推理的回复。
pub enum WorkerReply {
    Results {
        task: String,
        results: Vec<Results>,
        /// 带标注/可视化的 JPEG（框、深度图、语义掩码等）；无 `annotate` feature 时为 `None`。
        annotated: Option<Vec<u8>>,
    },
    Error(String),
}

/// 启动 worker 线程，返回命令发送端与线程句柄。
pub fn spawn(
    stream_tx: tokio::sync::broadcast::Sender<StreamFrame>,
) -> (Sender<Command>, std::thread::JoinHandle<()>) {
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || worker_loop(rx, stream_tx));
    (tx, handle)
}

fn worker_loop(rx: Receiver<Command>, stream_tx: tokio::sync::broadcast::Sender<StreamFrame>) {
    // 关闭底层库的逐帧 verbose 打印（服务端有自己的状态汇报）。
    ultralytics_inference::logging::set_verbose(false);

    let mut model: Option<YOLOModel> = None;
    let mut tracker: Option<ByteTracker> = None;
    let mut task: Option<String> = None;
    let mut stream: Option<SourceIterator> = None;

    loop {
        if stream.is_some() {
            // 流模式：先处理待命命令（热更 / 停止），再推一帧。
            let mut stop = false;
            let mut shutdown = false;
            while let Ok(cmd) = rx.try_recv() {
                match cmd {
                    Command::StopStream => stop = true,
                    Command::Shutdown => {
                        stop = true;
                        shutdown = true;
                    }
                    Command::LoadModel {
                        path,
                        config,
                        track,
                        reply,
                    } => {
                        let res = reload(&mut model, &mut tracker, &mut task, &path, config, track);
                        if let Some(tx) = reply {
                            let _ = tx.send(res);
                        }
                    }
                    _ => {} // 流模式下忽略单图请求
                }
            }
            if stop {
                stream = None;
                if shutdown {
                    break;
                }
                continue;
            }

            match stream.as_mut().unwrap().next() {
                Some(Ok((image, meta))) => {
                    let path = meta.path.clone();
                    if let Ok(results) = predict_and_track(&mut model, &mut tracker, &image, path)
                        && let Some(result) = results.first()
                    {
                        let value = result_to_json(result, task.as_deref().unwrap_or(""), &meta);
                        if let Ok(jpeg) = encode_jpeg(&image) {
                            let _ = stream_tx.send(StreamFrame {
                                jpeg,
                                result: value,
                            });
                        }
                    }
                }
                Some(Err(_)) => {}     // 解码失败：跳过该帧
                None => stream = None, // 流结束
            }
        } else {
            // 空闲模式：阻塞等命令。
            match rx.recv() {
                Ok(Command::LoadModel {
                    path,
                    config,
                    track,
                    reply,
                }) => {
                    let res = reload(&mut model, &mut tracker, &mut task, &path, config, track);
                    if let Some(tx) = reply {
                        let _ = tx.send(res);
                    }
                }
                Ok(Command::ProcessImage { image, reply }) => {
                    let task_name = task.clone().unwrap_or_default();
                    let rep = match predict_and_track(
                        &mut model,
                        &mut tracker,
                        &image,
                        String::new(),
                    ) {
                        Ok(results) => {
                            // detect 由前端自己画框（含 track_id / 轨迹）；服务端不再生成标注图。
                            // 既省一次绘制，也避免容器/离线环境下为每帧反复下载标注字体。
                            let annotated = if task_name == "detect" {
                                None
                            } else {
                                results.first().and_then(|r| annotate_jpeg(&image, r))
                            };
                            WorkerReply::Results {
                                task: task_name,
                                results,
                                annotated,
                            }
                        }
                        Err(e) => WorkerReply::Error(e),
                    };
                    let _ = reply.send(rep);
                }
                Ok(Command::StartStream { source }) => match SourceIterator::new(source) {
                    Ok(iter) => stream = Some(iter),
                    Err(e) => eprintln!("[worker] 打开流失败: {e}"),
                },
                Ok(Command::StopStream) => {}
                Ok(Command::Shutdown) | Err(_) => break,
            }
        }
    }
}

/// 加载（热切换）模型并重置追踪器。
///
/// 失败时**保留原有模型**（热切换失败不该把正在跑的服务打断），只把错误回给调用方。
fn reload(
    model: &mut Option<YOLOModel>,
    tracker: &mut Option<ByteTracker>,
    task: &mut Option<String>,
    path: &str,
    config: InferenceConfig,
    track: bool,
) -> std::result::Result<LoadInfo, String> {
    match YOLOModel::load_with_config(path, config) {
        Ok(m) => {
            let provider = m.execution_provider().to_string();
            let task_name = m.task().as_str().to_string();
            *task = Some(task_name.clone());
            *model = Some(m);
            *tracker = if track {
                Some(ByteTracker::new(TrackParams::default()))
            } else {
                None
            };
            eprintln!("[worker] 已加载模型: {path} | 任务: {task_name} | 设备: {provider}");
            Ok(LoadInfo {
                provider,
                task: task_name,
            })
        }
        Err(e) => {
            eprintln!("[worker] 模型加载失败: {e}");
            Err(e.to_string())
        }
    }
}

/// 单张推理 + 追踪（detect 任务时给每个框附加 track_id）。
fn predict_and_track(
    model: &mut Option<YOLOModel>,
    tracker: &mut Option<ByteTracker>,
    image: &DynamicImage,
    path: String,
) -> Result<Vec<Results>, String> {
    let m = model.as_mut().ok_or_else(|| "尚未加载模型".to_string())?;
    let mut results = m.predict_image(image, path).map_err(|e| e.to_string())?;
    for result in &mut results {
        if let (Some(t), Some(boxes)) = (tracker.as_mut(), result.boxes.as_ref()) {
            result.boxes = Some(track_boxes(boxes, t));
        }
    }
    Ok(results)
}

/// 把 `DynamicImage` 编码为 JPEG 字节。
fn encode_jpeg(img: &DynamicImage) -> Result<Vec<u8>, image::ImageError> {
    let mut buf = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut buf);
    img.write_to(&mut cursor, image::ImageFormat::Jpeg)?;
    Ok(buf)
}

/// 生成带标注/可视化的 JPEG（框、深度图、语义掩码等）。无 `annotate` feature 时为 `None`。
#[cfg(feature = "annotate")]
fn annotate_jpeg(image: &DynamicImage, result: &Results) -> Option<Vec<u8>> {
    let annotated = ultralytics_inference::annotate::annotate_image(image, result, None);
    encode_jpeg(&annotated).ok()
}

#[cfg(not(feature = "annotate"))]
fn annotate_jpeg(_image: &DynamicImage, _result: &Results) -> Option<Vec<u8>> {
    None
}
