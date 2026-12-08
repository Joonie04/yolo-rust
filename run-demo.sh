#!/usr/bin/env sh
# yolo-rust 演示启动器：启动 --demo 服务并打开浏览器。Ctrl+C 停止。
# 发布包直接运行；仓库里运行会自动找 target/release 或 target/debug 中较新的二进制。
set -eu
cd "$(dirname "$0")"

BIN=./yolo-rust
if [ ! -x "$BIN" ]; then
  BIN=""
  for c in ./target/release/yolo-rust ./target/debug/yolo-rust; do
    [ -x "$c" ] || continue
    if [ -z "$BIN" ] || [ "$c" -nt "$BIN" ]; then BIN="$c"; fi
  done
fi
if [ -z "$BIN" ]; then
  echo "未找到 yolo-rust 可执行文件。先 cargo build --release，或使用发布包里的 run-demo.sh。" >&2
  exit 1
fi
if ! "$BIN" --help 2>&1 | grep -q -- "--demo"; then
  echo "当前二进制不支持 --demo（可能已过期）。请先 cargo build --release，或使用发布包。" >&2
  exit 1
fi

URL="http://127.0.0.1:8000"
prev=""
for a in "$@"; do
  case "$a" in
    --port=*) URL="http://127.0.0.1:${a#--port=}" ;;
  esac
  if [ "$prev" = "--port" ]; then URL="http://127.0.0.1:$a"; fi
  prev="$a"
done

(
  sleep 2
  if command -v open >/dev/null 2>&1; then open "$URL"
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL"
  else echo "浏览器打开 $URL"
  fi
) &

exec "$BIN" serve --demo "$@"
