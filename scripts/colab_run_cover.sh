#!/usr/bin/env bash
set -euo pipefail

# 服务器端一键调度 Colab T4 跑 AI 翻唱（S1~S6），针对 3M 上行优化：
# - 若 --song 为 http(s) URL，直接交由 Colab 云端下载（0 占用服务器带宽）
# - 若 --song 为大于 10MB 的本地文件，自动用 ffmpeg 压成 320k MP3 后上传
# - 通过 colab exec 管道执行 Python 代码 + --env 传参（无 30s 超时限制）
# - 无论成功或异常，退出时通过 trap 自动释放 GPU 会话

COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
export HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:7890}"
export HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:7890}"

REPO_SLUG="${REPO_SLUG:-Q1Meng/1.git}"
DRIVE_BASE="${DRIVE_BASE:-/content/drive/MyDrive/AI-Song}"
GPU="${GPU:-T4}"
SESSION="${SESSION:-cover-$(date +%H%M%S)}"
KEEP_SESSION="${KEEP_SESSION:-0}"
MOUNT_DRIVE="${MOUNT_DRIVE:-0}"
AUTO_SETUP="${AUTO_SETUP:-1}"

SONG=""
MODEL="dafeiyu.pth"
KEY="0"
PITCH="0"
CHORUS="0"
START="-1"
DURATION="0"
VOCALS_ONLY="0"
NO_KARAOKE="0"
OUT="./cover_master.mp3"
TMP_MP3=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --song) SONG="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --key) KEY="$2"; shift 2 ;;
    --pitch) PITCH="$2"; shift 2 ;;
    --chorus) CHORUS="1"; shift 1 ;;
    --start) START="$2"; shift 2 ;;
    --duration) DURATION="$2"; shift 2 ;;
    --vocals-only) VOCALS_ONLY="1"; shift 1 ;;
    --no-karaoke) NO_KARAOKE="1"; shift 1 ;;
    --out) OUT="$2"; shift 2 ;;
    -s|--session) SESSION="$2"; shift 2 ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$SONG" ]]; then
  echo "用法: $0 --song <本地音频或URL> [--model dafeiyu.pth] [--chorus] [--out ./cover_master.mp3]" >&2
  exit 2
fi

cleanup() {
  if [[ -n "$TMP_MP3" && -f "$TMP_MP3" ]]; then
    rm -f "$TMP_MP3" || true
  fi
  if [[ "$KEEP_SESSION" != "1" ]]; then
    "$COLAB_BIN" --auth=oauth2 stop -s "$SESSION" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

echo "[server] 启动 Colab ($GPU) 会话: $SESSION"
"$COLAB_BIN" --auth=oauth2 new --gpu "$GPU" -s "$SESSION"

if [[ "$MOUNT_DRIVE" == "1" ]]; then
  "$COLAB_BIN" --auth=oauth2 drivemount -s "$SESSION" /content/drive
fi

BOOTSTRAP_ARGS=(
  --auth=oauth2 exec -s "$SESSION" --timeout 0
  --env "REPO_SLUG=$REPO_SLUG"
  --env "DRIVE_BASE=$DRIVE_BASE"
  --env "AUTO_SETUP=$AUTO_SETUP"
)
if [[ -n "${GITHUB_PAT:-}" ]]; then
  BOOTSTRAP_ARGS+=(--env "GITHUB_PAT=$GITHUB_PAT")
fi

"$COLAB_BIN" "${BOOTSTRAP_ARGS[@]}" <<'PYEOF'
import os, subprocess, sys, threading
from pathlib import Path

def run_stream(cmd):
    proc = subprocess.Popen(
        [str(x) for x in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    done = threading.Event()

    def _reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        done.set()

    def _beat():
        while not done.wait(15.0):
            print("[colab-keepalive] running...", flush=True)

    rt = threading.Thread(target=_reader, daemon=True)
    bt = threading.Thread(target=_beat, daemon=True)
    rt.start()
    bt.start()
    rc = proc.wait()
    rt.join()
    done.set()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit={rc}): {cmd}")

repo_dir = Path("/content/colab-workflows")
slug = os.environ["REPO_SLUG"]
pat = os.environ.get("GITHUB_PAT", "")
clean_url = f"https://github.com/{slug}"
clone_url = f"https://x-access-token:{pat}@github.com/{slug}" if pat else clean_url

if not (repo_dir / ".git").exists():
    run_stream(["git", "clone", "--depth", "1", clone_url, str(repo_dir)])
    run_stream(["git", "-C", str(repo_dir), "remote", "set-url", "origin", clean_url])
else:
    run_stream(["git", "-C", str(repo_dir), "pull", "--ff-only", clone_url, "main"])
    run_stream(["git", "-C", str(repo_dir), "remote", "set-url", "origin", clean_url])

setup_cmd = [
    sys.executable,
    str(repo_dir / "scripts" / "setup_colab.py"),
    "--drive-base", os.environ["DRIVE_BASE"],
    "--engines", "",
]
if os.environ.get("AUTO_SETUP", "1") == "1":
    setup_cmd.append("--install-deps")
else:
    setup_cmd.append("--check-only")

run_stream(setup_cmd)
PYEOF

REMOTE_SONG="$SONG"
if [[ ! "$SONG" =~ ^https?:// ]]; then
  if [[ ! -f "$SONG" ]]; then
    echo "找不到本地音频: $SONG" >&2
    exit 2
  fi
  SIZE_BYTES=$(wc -c < "$SONG")
  UPLOAD_SRC="$SONG"
  if (( SIZE_BYTES > 10485760 )) && command -v ffmpeg >/dev/null 2>&1; then
    TMP_MP3="/tmp/colab_upload_$(date +%s).mp3"
    echo "[server] 音频超过 10MB，正在压缩为 320k MP3 节省 3M 上行带宽..."
    ffmpeg -y -i "$SONG" -b:a 320k "$TMP_MP3" >/dev/null 2>&1
    UPLOAD_SRC="$TMP_MP3"
  fi
  REMOTE_SONG="/content/in_$(basename "$UPLOAD_SRC")"
  "$COLAB_BIN" --auth=oauth2 upload -s "$SESSION" "$UPLOAD_SRC" "$REMOTE_SONG"
fi

REMOTE_WORK="/content/cover_out"
OUT_EXT="${OUT##*.}"
"$COLAB_BIN" --auth=oauth2 exec -s "$SESSION" --timeout 0 \
  --env "CV_SONG=$REMOTE_SONG" \
  --env "CV_MODEL=$MODEL" \
  --env "CV_OUT=$REMOTE_WORK" \
  --env "CV_KEY=$KEY" \
  --env "CV_PITCH=$PITCH" \
  --env "CV_CHORUS=$CHORUS" \
  --env "CV_START=$START" \
  --env "CV_DURATION=$DURATION" \
  --env "CV_VOCALS_ONLY=$VOCALS_ONLY" \
  --env "CV_NO_KARAOKE=$NO_KARAOKE" \
  --env "CV_OUT_EXT=$OUT_EXT" <<'PYEOF'
import os, subprocess, sys, threading

def run_stream(cmd):
    proc = subprocess.Popen(
        [str(x) for x in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    done = threading.Event()

    def _reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        done.set()

    def _beat():
        while not done.wait(15.0):
            print("[colab-keepalive] running...", flush=True)

    rt = threading.Thread(target=_reader, daemon=True)
    bt = threading.Thread(target=_beat, daemon=True)
    rt.start()
    bt.start()
    rc = proc.wait()
    rt.join()
    done.set()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit={rc}): {cmd}")

os.environ["COVER_BASE"] = "/content/colab-workflows"
cmd = [
    sys.executable,
    "/content/colab-workflows/pipeline.py",
    "--song", os.environ["CV_SONG"],
    "--model", os.environ["CV_MODEL"],
    "--out", os.environ["CV_OUT"],
    "--key", os.environ["CV_KEY"],
    "--pitch", os.environ["CV_PITCH"],
]
if os.environ.get("CV_CHORUS") == "1":
    cmd.append("--chorus")
if os.environ.get("CV_START", "-1") != "-1":
    cmd.extend(["--start", os.environ["CV_START"]])
if os.environ.get("CV_DURATION", "0") != "0":
    cmd.extend(["--duration", os.environ["CV_DURATION"]])
if os.environ.get("CV_VOCALS_ONLY") == "1":
    cmd.append("--vocals-only")
if os.environ.get("CV_NO_KARAOKE") == "1":
    cmd.append("--no-karaoke")
if os.environ.get("CV_OUT_EXT") == "mp3":
    cmd.append("--out-mp3")

run_stream(cmd)
PYEOF

mkdir -p "$(dirname "$OUT")"
if [[ "$OUT_EXT" == "mp3" ]]; then
  "$COLAB_BIN" --auth=oauth2 download -s "$SESSION" "$REMOTE_WORK/master.mp3" "$OUT"
else
  "$COLAB_BIN" --auth=oauth2 download -s "$SESSION" "$REMOTE_WORK/master.wav" "$OUT"
fi
echo "[server] 翻唱完成并已拉回: $OUT"
