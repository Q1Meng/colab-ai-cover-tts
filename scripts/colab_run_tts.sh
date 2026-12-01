#!/usr/bin/env bash
set -euo pipefail

# 服务器端一键调度 Colab T4 跑多引擎真实情绪 TTS，跑完自动拉回音频并释放 GPU。
# 依赖：colab-cli（~/.local/bin/colab），代理 http://127.0.0.1:7890。
# 若仓库为 GitHub 私有库，请先设置只读环境变量 GITHUB_PAT=github_pat_xxx。

COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"
export HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:7890}"
export HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:7890}"

REPO_SLUG="${REPO_SLUG:-Q1Meng/1.git}"
DRIVE_BASE="${DRIVE_BASE:-/content/drive/MyDrive/AI-Song}"
GPU="${GPU:-T4}"
SESSION="${SESSION:-tts-$(date +%H%M%S)}"
KEEP_SESSION="${KEEP_SESSION:-0}"

TEXT=""
TEXT_FILE=""
SCRIPT_JSON=""
ENGINE="auto"
VOICE_PACK="nene"
REF=""
REF_TEXT=""
EMOTION=""
INTENSITY="0.6"
INSTRUCT=""
EMO_REF=""
OUT="./tts_out.wav"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --text) TEXT="$2"; shift 2 ;;
    --text-file) TEXT_FILE="$2"; shift 2 ;;
    --script-json) SCRIPT_JSON="$2"; shift 2 ;;
    --engine) ENGINE="$2"; shift 2 ;;
    --voice-pack) VOICE_PACK="$2"; shift 2 ;;
    --ref) REF="$2"; shift 2 ;;
    --ref-text) REF_TEXT="$2"; shift 2 ;;
    --emotion) EMOTION="$2"; shift 2 ;;
    --intensity) INTENSITY="$2"; shift 2 ;;
    --instruct) INSTRUCT="$2"; shift 2 ;;
    --emo-ref) EMO_REF="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    -s|--session) SESSION="$2"; shift 2 ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$TEXT" && -z "$TEXT_FILE" && -z "$SCRIPT_JSON" ]]; then
  echo "用法: $0 --text \"[温柔]你好[开心:0.85]出发吧\" [--engine auto|indextts2|cosyvoice2|qwen3] [--voice-pack nene] [--out ./tts_out.wav]" >&2
  exit 2
fi

cleanup() {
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

REMOTE_REF=""
if [[ -n "$REF" ]]; then
  REMOTE_REF="/content/tts_in_$(basename "$REF")"
  "$COLAB_BIN" --auth=oauth2 upload -s "$SESSION" "$REF" "$REMOTE_REF"
fi

REMOTE_EMO_REF=""
if [[ -n "$EMO_REF" ]]; then
  REMOTE_EMO_REF="/content/tts_emo_$(basename "$EMO_REF")"
  "$COLAB_BIN" --auth=oauth2 upload -s "$SESSION" "$EMO_REF" "$REMOTE_EMO_REF"
fi

REMOTE_TEXT_FILE=""
if [[ -n "$TEXT_FILE" ]]; then
  REMOTE_TEXT_FILE="/content/tts_script.txt"
  "$COLAB_BIN" --auth=oauth2 upload -s "$SESSION" "$TEXT_FILE" "$REMOTE_TEXT_FILE"
fi

REMOTE_SCRIPT_JSON=""
if [[ -n "$SCRIPT_JSON" ]]; then
  REMOTE_SCRIPT_JSON="/content/tts_script.json"
  "$COLAB_BIN" --auth=oauth2 upload -s "$SESSION" "$SCRIPT_JSON" "$REMOTE_SCRIPT_JSON"
fi

REMOTE_OUT="/content/tts_out.${OUT##*.}"
CMD=(python3 /content/colab-workflows/lib/tts_synth.py --engine "$ENGINE" --out "$REMOTE_OUT" --intensity "$INTENSITY")
[[ -n "$VOICE_PACK" ]] && CMD+=(--voice-pack "$VOICE_PACK")
[[ -n "$TEXT" ]] && CMD+=(--text "$TEXT")
[[ -n "$REMOTE_TEXT_FILE" ]] && CMD+=(--text-file "$REMOTE_TEXT_FILE")
[[ -n "$REMOTE_SCRIPT_JSON" ]] && CMD+=(--script-json "$REMOTE_SCRIPT_JSON")
[[ -n "$REMOTE_REF" ]] && CMD+=(--ref "$REMOTE_REF")
[[ -n "$REF_TEXT" ]] && CMD+=(--ref-text "$REF_TEXT")
[[ -n "$EMOTION" ]] && CMD+=(--emotion "$EMOTION")
[[ -n "$INSTRUCT" ]] && CMD+=(--instruct "$INSTRUCT")
[[ -n "$REMOTE_EMO_REF" ]] && CMD+=(--emo-ref "$REMOTE_EMO_REF")

ESCAPED_CMD=$(printf '%q ' "${CMD[@]}")
"$COLAB_BIN" --auth=oauth2 exec -s "$SESSION" -- bash -lc "export COVER_BASE=/content/colab-workflows; $ESCAPED_CMD"

mkdir -p "$(dirname "$OUT")"
"$COLAB_BIN" --auth=oauth2 download -s "$SESSION" "$REMOTE_OUT" "$OUT"
echo "[server] TTS 完成并已拉回: $OUT"
