#!/usr/bin/env bash
set -euo pipefail

# 服务器端一键调度 Colab T4 跑 AI 翻唱（S1~S6），针对 3M 上行优化：
# - 若 --song 为 http(s) URL，直接交由 Colab 云端下载（0 占用服务器带宽）
# - 若 --song 为大于 10MB 的本地文件，自动用 ffmpeg 压成 320k MP3 后上传
# - 无论成功或异常，退出时通过 trap 自动释放 GPU 会话

COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
export HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:7890}"
export HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:7890}"

REPO_SLUG="${REPO_SLUG:-Q1Meng/1.git}"
DRIVE_BASE="${DRIVE_BASE:-/content/drive/MyDrive/AI-Song}"
GPU="${GPU:-T4}"
SESSION="${SESSION:-cover-$(date +%H%M%S)}"
KEEP_SESSION="${KEEP_SESSION:-0}"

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
"$COLAB_BIN" --auth=oauth2 drivemount -s "$SESSION" /content/drive

CLONE_URL="https://github.com/${REPO_SLUG}"
if [[ -n "${GITHUB_PAT:-}" ]]; then
  CLONE_URL="https://x-access-token:${GITHUB_PAT}@github.com/${REPO_SLUG}"
fi

"$COLAB_BIN" --auth=oauth2 exec -s "$SESSION" -- bash -c "
set -e
if [ ! -d /content/colab-workflows/.git ]; then
  git clone --depth 1 '$CLONE_URL' /content/colab-workflows
else
  git -C /content/colab-workflows pull --ff-only
fi
python3 /content/colab-workflows/scripts/setup_colab.py --drive-base '$DRIVE_BASE' --check-only
"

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
CMD=(python3 /content/colab-workflows/pipeline.py --song "$REMOTE_SONG" --model "$MODEL" --out "$REMOTE_WORK" --key "$KEY" --pitch "$PITCH")
[[ "$CHORUS" == "1" ]] && CMD+=(--chorus)
[[ "$START" != "-1" ]] && CMD+=(--start "$START")
[[ "$DURATION" != "0" ]] && CMD+=(--duration "$DURATION")
[[ "$VOCALS_ONLY" == "1" ]] && CMD+=(--vocals-only)
[[ "$NO_KARAOKE" == "1" ]] && CMD+=(--no-karaoke)
[[ "${OUT##*.}" == "mp3" ]] && CMD+=(--out-mp3)

ESCAPED_CMD=$(printf '%q ' "${CMD[@]}")
"$COLAB_BIN" --auth=oauth2 exec -s "$SESSION" -- bash -lc "export COVER_BASE=/content/colab-workflows; $ESCAPED_CMD"

mkdir -p "$(dirname "$OUT")"
if [[ "${OUT##*.}" == "mp3" ]]; then
  "$COLAB_BIN" --auth=oauth2 download -s "$SESSION" "$REMOTE_WORK/master.mp3" "$OUT"
else
  "$COLAB_BIN" --auth=oauth2 download -s "$SESSION" "$REMOTE_WORK/master.wav" "$OUT"
fi
echo "[server] 翻唱完成并已拉回: $OUT"
