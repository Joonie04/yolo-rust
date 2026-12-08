# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目定位

配置驱动的 YOLO 推理项目（package/bin 名 `yolo-rust`，lib crate 名 `yolo_rust`，edition 2024 / MSRV 1.92）。它是对 vendored 底层库 **`ultralytics-inference`**（path 依赖，位于 `vendor/inference`，基于 ONNX Runtime）的一层薄封装：业务层只写 TOML 配置（`config/*.toml`），推理逻辑、模型、任务全交给底层库。覆盖 7 类任务（detect / segment / semantic / depth / classify / pose / obb）× 4 类输入（image / directory / glob / video+webcam+stream）。

## 硬性约定

- **项目根 `.claude` 文件是唯一站立指令**：「每次任务结束后，记得更新开发文档」。改完代码必须同步更新 `docs/roadmap.md`（阶段完成情况）、`docs/deploy.md`、`docs/plan.md` 等对应文档。
- **外层项目现已 git 化**（含 `.git`，远程 `github.com/Joonie04/yolo-rust`）。
- **`vendor/inference/` 是上游 `ultralytics/inference` 的 vendored 副本**，带自己的 `AGENTS.md`（Delete > Replace > Add、git worktree、绝不 push main）。优先在外层解决；确需改动底层时遵守其 AGENTS.md，且不要在 vendored 副本内 push。

## 命令

```bash
# CLI 入口（src/main.rs）：缺省 = 配置文件推理；另有一键 flag 模式
cargo run -- --model models/det/yolo26n.onnx --image data/bus.jpg  # 一键单图推理（出框 + JSON）
cargo run -- config/config.toml           # 推理（单图/目录/glob/视频/流）
cargo run -- bench config/bench.toml      # 工程基准 → <bench.dir>/bench_report.json
cargo run -- eval config/eval.toml        # 精度评估 → <eval.dir>/eval_report.json
cargo run -- serve --model models/det/yolo26n.onnx --track   # 本地 web 推理服务（上传/热更/追踪），浏览器开 http://127.0.0.1:8000
cargo run -- serve --demo                                # 演示模式：自动选 yolo26n + 开追踪 + 内置示例图片/视频
./run-demo.sh                                            # 演示启动器：找 ./yolo-rust 或 target/{release,debug}，自动开浏览器（Windows 用 run-demo.cmd）

# GPU/后端 feature（在根 Cargo.toml 里透传给 ultralytics-inference）
cargo run --release --features cuda -- config/config.toml          # NVIDIA CUDA
cargo run --release --features "cuda tensorrt" -- bench config/bench_tensorrt_fp16.toml
cargo run --release --features directml -- config/config.toml      # Windows GPU
cargo run --release --features video -- config/video.toml          # 视频/流（需 FFmpeg + libclang）

# 代码卫生
cargo fmt
cargo clippy --all-targets
```

- **外层 crate 没有单元/集成测试**（`src/` 下无 `#[cfg(test)]`，无 `tests/`）。有效冒烟测试 = 跑一个最小 config（如 `config/detect.toml` 出检测、`config/bench.toml` 出报告）。底层库自身的测试/lint 命令见 `vendor/inference/AGENTS.md`。例外：`src/tracking/` 有单元测试（合成检测序列钉死 id 稳定性/找回/移除），`cargo test --lib tracking` 跑。
- `default` feature 只有 `annotate`。视频推理必须 `--features video`（`engine.rs` 会在运行时拦截并提示）。
- `Cargo.toml` 还透传声明了 `visualize` / `openvino` / `coreml` 三个 feature，但外层业务层当前不使用（默认也只开 `annotate`，未含 `visualize`——底层库自己的默认才是 `annotate + visualize`）。
- 首次构建会联网下载 ONNX Runtime 二进制（走 ort 的 `download-binaries`）。

## 架构（大图）

数据流：**config → `src/config.rs` 加载校验 → 映射为库 `InferenceConfig` → `src/engine.rs` 驱动 `YOLOModel` → `src/source.rs` 遍历输入 → `src/output.rs` 落盘 JSON + 标注图**。

`src/` 十一个模块，职责单一：

| 模块 | 职责 |
|------|------|
| `main.rs` | 极薄 CLI：解析子命令（`bench`/`eval`/`serve`/缺省=推理），转发到 lib 入口 |
| `lib.rs` | pub 入口 `run` / `bench` / `eval` / `serve` |
| `error.rs` | 统一 `AppError`（`thiserror`）+ `Result` 别名，`lib.rs` 里 `pub use` 导出 |
| `config.rs` | 三套配置 `AppConfig` / `BenchConfig` / `EvalConfig`，`deny_unknown_fields` + 语义校验；`InferenceSettings::to_inference_config()` 把可选项映射为库的 `InferenceConfig`；`AppConfig` 另有 `[track]` 段 |
| `engine.rs` | `InferenceEngine::run`：加载模型 → 开源 → 逐张 `predict_image` → 单张失败不中断（记入 `failures`）；detect + `[track]` 开启时逐帧跑 ByteTrack |
| `source.rs` | 配置的 `source.type` 字符串 → 库 `Source` 枚举 → `SourceIterator` |
| `output.rs` | JSON「公共信封 + 任务载荷」（detections/masks/keypoints/obb/probs/semantic/depth），坐标归一化到 [0,1]，追踪结果带 `track_id`；`result_to_json()` 为 pub 自由函数（web 服务复用）；标注图/视频经 `SaveResults` 编码线程落盘 |
| `bench.rs` | 整批图先载入内存（排除磁盘 I/O），预热 → 计时 → `sysinfo` 采样峰值 RSS；`batch>1` 走 `predict_batch` |
| `eval.rs` | 按 `model.task()` 自动分派：detect=mAP@0.5:0.95（101 点插值）、classify=top1/top5、pose=OKS mAP+PCK@0.5、segment=掩码 IoU、semantic=mIoU、obb=旋转 IoU；预测与真值按**类别名称**对齐 |
| `tracking/` | 自研 ByteTrack（`kalman` / `association` 匈牙利 / `track` / `mod`），**放在外层而非 vendor**；`track_boxes()` 把 vendor `Boxes` 重建成 N×7 带 `track_id` |
| `server/` | `yolo-rust serve` 本地 web 服务（axum）：`worker.rs`（独占模型的 std 线程，流式逐帧读源→推理→追踪→广播）、`routes.rs`（上传/热更/流控）、`ws.rs`（WebSocket 推帧）、`frontend/index.html`（单文件前端，`include_str!` 内嵌） |

**关键约束**：config 里的 `model.path` / `source.path` / `[output].dir` 都是**相对工作目录**，所以二进制必须从仓库根（或部署根）启动。这正是 `deploy/run.sh` 先 `cd` 到自身目录再 `exec` 的原因。

## 追踪 + Web 服务（3.0）

- **ByteTrack 是自研、放外层**（`src/tracking/`），vendor 只预留了结果类型（`Boxes` N×7 = `[x1,y1,x2,y2,track_id,conf,cls]`，`is_track()`/`id()` 自动识别）。接入方式：`track_boxes(&boxes, &mut tracker)` 把 `Boxes` 重建成 7 列，下游 JSON/annotate 直接读 `id()`。class-agnostic（匹配不看类别）、只做 detect；segment/pose/obb 追踪延后。默认阈值：track_thresh=0.5 / det_thresh=0.6 / match_thresh=0.8 / track_buffer=30。
- **模型线程亲和**：ORT 的 CUDA graph / IoBinding 绑线程。所以 `server/worker.rs` 用**独立 std 线程独占模型，且在该线程内加载模型**（绝不跨线程搬已加载的模型）。命令经 `std::sync::mpsc`，流式结果经 `tokio::sync::broadcast` fan-out 给 WS。
- **热更 = 重建模型，且等结果**：`YOLOModel` 无 `set_conf`/`set_iou` setter，参数/模型/任务热更都走 `YOLOModel::load_with_config(new)`（ONNX 已缓存，秒级；DirectML/CUDA 首载仍可能数秒）。`LoadModel` 命令带 `reply` 通道，`POST /api/config` 用 `spawn_blocking` 等到真正加载完成才返回（provider/task 一并回传）；失败时**回滚到上一份已生效状态**，worker 里的旧模型继续可用。
- **状态与后端列表**：`ServiceState` 含 `loading / provider / task / error`；`/api/status` 另返回 `backends`（`cfg!(feature=...)` 编译期判定，如 `["cpu","directml:0"]`）。前端设备下拉只列这些后端，不会出现"选了 cuda 却回退 CPU"的困惑；启动也可 `--device` 指定。
- **新依赖**：`ndarray`（`^0.17`，必须与 vendor 的 `Boxes` 同版本）、`axum`/`tokio`/`futures-util`（web 服务）。`lapjv` 因依赖 `ndarray 0.12` 与 vendor 冲突被弃用，改用自研匈牙利（`association.rs`）。前端零依赖（单文件 vanilla JS，`include_str!` 内嵌，WS 二进制帧 = `[4 字节 LE JSON 长][JSON][JPEG]`）。
- **视频/流实时需 `--features video`**：图片上传路径不依赖它；`routes.rs` 对 video/webcam/stream 源在缺 feature 时返回明确错误。worker 里 `set_verbose(false)` 关掉底层逐帧打印。
- **前端交互约定**：底部通栏状态栏（加载中 / 已就绪 / 失败 / 耗时 / provider）；视频播放条只在**载入视频后**出现（`[hidden]` 对 `display:flex` 生效靠全局 `[hidden]{display:none!important}`），空格播放、← → 逐帧；detect 前端自己画框（才能画轨迹和 track_id），seg/pose/obb/depth/sem/cls 直接展示服务端标注图。服务端对 detect 返回 `annotated: null`（省一次绘制，也避免离线/容器里逐帧重试下载 Arial 字体）。任务目录按模型**父目录**识别（兼容 `/opt/.../det/x.onnx` 与裸文件名），模型下拉会保留已应用的绝对路径模型。加载期间执行按钮禁用。
- **演示模式**：`serve --demo` 自动选模型（本地 `models/det/yolo26n.onnx`，否则下载 `yolo26n.onnx`）并默认开追踪；示例图片/视频用 `include_bytes!` 编进二进制（`data/bus.jpg` 136KB + `data/sample.mp4` 212KB），经 `/api/sample/{image,video}` 提供，不依赖工作目录。示例视频自动循环播放，模型仍在加载时点播放会等加载完成再播。

## GPU / ORT 要点（已在服务器实测）

- feature 链：`yolo-rust --features cuda tensorrt` → `ultralytics-inference/{cuda,tensorrt}` → `ort/{cuda,tensorrt}`。没有 `nvidia` 别名，直接写 `cuda` 或 `cuda tensorrt`。
- 构建期用 `ORT_LIB_LOCATION=<官方 gpu_cuda13 的 lib/>` + `ORT_PREFER_DYNAMIC_LINK=1` 可跳过 ort 下载、动态链 `.so`（Linux 服务器已验证；官方包需 glibc 2.28，Ubuntu 22.04 可用）。
- 运行期 `LD_LIBRARY_PATH` 要含 `onnxruntime/lib` 与（TensorRT 时）pip `tensorrt-cu13` 的 `site-packages/tensorrt_libs/`——后者 `deploy/run.sh` 已自动探测。
- **`quantize = "int8"` 在 vendored crate 里只解析、无推理路径**，TensorRT EP 会回退 FP32；唯一真实的运行时量化是 **fp16**。device 写法 `tensorrt:0` / `cuda:0` 由库的 `Device::from_str` 解析。
- Windows 开发机：`video` feature 的 FFmpeg 已 vendor 到 `third_party/ffmpeg/`，路径由 `.cargo/config.toml` 的 `[env]` 注入（`FFMPEG_DIR`、`LIBCLANG_PATH`——后者是机器相关路径 `D:/anaconda3/Library/bin`）。Cargo `[env]` 不支持按 `cfg` 作用域（见该文件注释）。

## 部署

- **`deploy/assemble.sh`**：一键「构建 + 组装」自包含部署目录（`--tensorrt` / `--cuda` / `--skip-build`，`DEP`/`ORT_LIB` 可用环境变量覆盖），自动排除 `data/` 里 `coco2017/eval/equiv` 大目录、删除 `.pt` 只留 `.onnx`。
- **`deploy/run.sh`**：部署目录入口，固化 `LD_LIBRARY_PATH`（含 TensorRT 自动探测）并从自身目录启动。
- **预编译二进制（CI）**：`.github/workflows/release.yml` 在推 tag `v*` 时构建 Windows/Linux x64 CPU 二进制并发 GitHub Release；`workflow_dispatch` 可手动触发（仅构建 + 上传 artifact）。发布包 = 二进制 + `models/det/yolo26n.onnx`（CI 从 ultralytics assets 下载）+ `data/{bus.jpg,sample.mp4}` + `run-demo.{cmd,sh}` + LICENSE/README，解压即可演示；两平台均 pyke 静态链接；Linux 构建在 ubuntu-24.04（glibc 2.39），二进制需 glibc 2.39+（Ubuntu 24.04+）——官方 ORT 1.28.0 无 GitHub/PyPI manylinux 发布，做不了 22.04 便携版，22.04 用 `docs/deploy.md` 的 assemble.sh。`copy-dylibs` 从 CPU 基础 feature 移到 GPU feature。GPU 后端仍需目标机按 `docs/deploy.md` 源码构建。
- **Docker（CI）**：根 `Dockerfile`（多阶段：ubuntu:24.04 builder 编译 → ubuntu:24.04 runtime）+ `.dockerignore`；builder 阶段下载 `yolo26n.onnx` 到 `/opt/yolo-rust/models/det`，runtime 设 `CMD` 为 `serve --demo --host 0.0.0.0 --model ...`，所以 `docker run --rm -p 8000:8000 ghcr.io/<owner>/yolo-rust:latest` 即为演示模式；单图用法 `docker run --rm -v "$PWD:/data" ghcr.io/<owner>/yolo-rust --model yolo26n.onnx --image data/bus.jpg`。
- 完整部署/验证清单见 `docs/deploy.md`；分阶段路线图与完成状态见 `docs/roadmap.md`。

## 其它

- `utils/`：`export_onnx.py`（.pt→.onnx）、`make_synthetic_coco.py` 等生成合成 GT、`bench_compare.py`（汇总 bench 报告）、`gen_report.py`（生成 `docs/report.md`）。跑 Python 脚本请加 `python -I`（仓库内脚本与数据互不污染）。
- `scripts/`：`bench.sh` / `bench.ps1`（一键复现 CPU 基准：自动下载模型 + 跑基准 + 出对比表）。`utils/stage_linux_upload.ps1` 生成 Linux 部署用的干净 `.cargo/config.toml`（去掉 Windows 专用 `[env]`）。
- `examples/`：`make_segment_gt` / `make_semantic_gt` / `make_obb_gt` 生成合成评估真值。
- 模型放 `models/<task>/`（仅 `.onnx` 参与部署，`.pt` 已被 `.gitignore` 排除）；评估大数据在 `data/coco2017`、`data/eval`、`data/equiv`。
