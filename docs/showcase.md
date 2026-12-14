# 发布帖草稿（v0.2.0）

> 用途：对外发布 / 收集第一批陌生用户反馈。发帖前把 `docs/demo.gif` 作为图片上传（或使用 raw 链接）。
> 仓库：<https://github.com/Joonie04/yolo-rust> · Release：<https://github.com/Joonie04/yolo-rust/releases/tag/v0.2.0>
> 演示动图：<https://raw.githubusercontent.com/Joonie04/yolo-rust/main/docs/demo.gif>

## 中文版（V2EX / 知乎 / Rust 中文社区）

**标题**：用 Rust 写了一个本地 YOLO 推理台：推理 + ByteTrack 追踪一体，`docker run` 30 秒就能试

**正文**：

最近把项目整理到了 `v0.2.0`，核心想解决一个具体问题：**本地跑目标检测，还要自己接一套追踪，太麻烦。**

`yolo-rust` 把推理和追踪做在了一起：

- **推理**：基于 ONNX Runtime（vendored `ultralytics-inference`），覆盖 detect / segment / semseg / depth / classify / pose / obb 7 类任务；支持图片、目录、glob、视频、摄像头、RTSP/RTMP/HTTP 流。
- **追踪**：自己用 Rust 实现的 ByteTrack（卡尔曼 + 匈牙利匹配 + 两阶段关联），检测结果直接带 `track_id`，JSON / 标注图 / Web 画面都能看到。
- **Web 推理台**：`yolo-rust serve` 起一个本地 axum 服务，浏览器上传图/视频、实时画面带 `track_id` 和轨迹线；**不重启进程**就能热切模型、任务和参数（conf / iou / device），加载中/失败在底部状态栏有明确反馈，失败会回滚到上一个可用模型。
- **工程/评估**：`bench`（延迟分位 / 吞吐 / RSS）和 `eval`（各任务精度指标），配置驱动 CLI（TOML）。

**30 秒试试**：

```bash
docker run --rm -p 8000:8000 ghcr.io/joonie04/yolo-rust:latest
```

打开 <http://127.0.0.1:8000>，点左侧「载入示例视频」，就能看到带 `#track_id` 的检测框和轨迹。

不想用 Docker 的话，Release 里有 Windows / Linux 预编译包（含模型和示例素材，解压运行启动器即可）：

<https://github.com/Joonie04/yolo-rust/releases/tag/v0.2.0>

或者源码：

```bash
cargo run --release -- serve --demo
```

**目前的限制（先说清楚）**：

- 追踪目前只支持 detect；segment / pose / obb 的追踪还没做。
- 预编译包和 Docker 镜像只开了 CPU；Windows DirectML、CUDA、TensorRT 需要在目标机按 `--features directml/cuda/tensorrt` 源码构建。
- 摄像头 / 视频流实时推流需要源码构建时加 `--features video`（依赖 FFmpeg）；预编译包支持本地视频逐帧推理。
- Linux 预编译二进制需要 glibc 2.39+（Ubuntu 24.04+）；22.04 可以用仓库里的 bundled ORT 库从源码构建，步骤在 README。
- 许可证 AGPL-3.0（继承自上游 `ultralytics-inference`）。

想看的是：**你会不会真的拿它跑自己的视频？** 如果有卡住的地方、或者你希望优先补哪块（多模型并行 / seg-pose-obb 追踪 / 摄像头预编译 / 别的），欢迎直接回帖或开 issue。

---

## English version (r/rust / Hacker News)

**Title**: Show r/rust: yolo-rust — a local YOLO inference workbench with built-in ByteTrack tracking

**Body**:

I packaged my YOLO inference work into a single Rust binary + web UI, with one goal: **run local object detection and tracking without stitching two pipelines together.**

What's in `v0.2.0`:

- **Inference**: ONNX Runtime via vendored `ultralytics-inference`; 7 tasks (detect / segment / semantic / depth / classify / pose / obb) across images, directories, globs, video, webcam, RTSP/RTMP/HTTP streams.
- **Tracking**: ByteTrack written in Rust (Kalman filter, Hungarian assignment, two-stage association). Detection JSON carries `track_id`; the web canvas draws boxes, IDs and trails.
- **Web workbench**: `yolo-rust serve` (axum). Upload images/video, watch per-frame results, and hot-swap model / task / params without restarting the process. Load state and failures are surfaced in the status bar; a failed reload rolls back to the previous model.
- **Bench/eval**: latency percentiles/throughput/RSS benchmarking and per-task accuracy evaluation from TOML configs.

**Try it in 30 seconds**:

```bash
docker run --rm -p 8000:8000 ghcr.io/joonie04/yolo-rust:latest
```

Open <http://127.0.0.1:8000> and click "载入示例视频" (load sample video) on the left. A GIF of it is here:
<https://raw.githubusercontent.com/Joonie04/yolo-rust/main/docs/demo.gif>

Or from source:

```bash
cargo run --release -- serve --demo
```

Prebuilt Windows/Linux packages (with model + samples + launcher) are at <https://github.com/Joonie04/yolo-rust/releases/tag/v0.2.0>.

**Known limitations**:

- Tracking currently supports detect only; seg/pose/obb tracking is not implemented yet.
- Prebuilt binaries and the Docker image are CPU-only; DirectML / CUDA / TensorRT require building with the corresponding feature flags.
- Live webcam/RTSP streaming requires building with `--features video` (FFmpeg). The prebuilt packages support local video frame-by-frame inference.
- Linux prebuilt binary requires glibc 2.39+ (Ubuntu 24.04+); Ubuntu 22.04 can build from source with the bundled ORT library (see README).
- AGPL-3.0 (inherited from upstream `ultralytics-inference`).

I'd love to know what breaks when you point it at your own video, and which of these you'd want first: multi-model parallel sessions, seg/pose/obb tracking, or prebuilt webcam/stream builds.
