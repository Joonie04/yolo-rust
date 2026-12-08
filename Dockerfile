# CPU 推理镜像（多阶段：builder 编译 → runtime 只含二进制）。
#
# 用法：
#   docker build -t yolo-rust .
#   docker run --rm -p 8000:8000 yolo-rust           # 演示模式：浏览器打开 http://127.0.0.1:8000
#   docker run --rm -v "$PWD:/data" yolo-rust --model yolo26n.onnx --image data/bus.jpg
#
# 预构建镜像（推 tag 时自动发到 GHCR）：见 .github/workflows/release.yml。
#
# 说明：
#   - builder/runtime 用 ubuntu:24.04（glibc 2.39）：pyke 静态 ORT 用 GCC 13 + glibc 2.38 编译，
#     需 glibc ≥ 2.38 才能链接/运行。
#   - runtime 装 libssl3（下载模型需 TLS）+ ca-certificates。二进制为单文件（静态链接 ORT）。

FROM ubuntu:24.04 AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates build-essential pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

# 演示用模型：单独下载，源码变化不会让它失效。
RUN mkdir -p /out/models/det \
    && curl -fL -o /out/models/det/yolo26n.onnx \
       https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.onnx

WORKDIR /app
COPY . .
# cargo 缓存挂载：改业务代码时只重编本 crate，依赖不必每次全量重编。
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/app/target \
    cargo build --release --locked \
    && cp target/release/yolo-rust /out/yolo-rust

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends libssl3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /out/yolo-rust /usr/local/bin/yolo-rust
COPY --from=builder /out/models/det /opt/yolo-rust/models/det
WORKDIR /data
EXPOSE 8000
ENTRYPOINT ["yolo-rust"]
# 无参数运行 = 演示模式（示例素材已编译进二进制，模型在镜像内）。
# 传参可覆盖，例如：docker run ... yolo-rust --model yolo26n.onnx --image data/bus.jpg
CMD ["serve", "--demo", "--host", "0.0.0.0", "--model", "/opt/yolo-rust/models/det/yolo26n.onnx"]
