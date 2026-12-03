#!/usr/bin/env bash
set -euo pipefail

# Remote Colab T4 runner for multi-engine emotional TTS:
# - Streams Python execution over colab exec (--timeout 0) with 15s keepalive heartbeats
# - Automatically downloads output audio and stops the Colab GPU session on exit

COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"

REPO_SLUG="${REPO_SLUG:-Q1Meng/colab-ai-cover-tts.git}"
DRIVE_BASE="${DRIVE_BASE:-/content/drive/MyDrive/AI-Song}"
GPU="${GPU:-T4}"
SESSION="${SESSION:-tts-$(date +%H%M%S)}"
KEEP_SESSION="${KEEP_SESSION:-0}"
MOUNT_DRIVE="${MOUNT_DRIVE:-0}"
AUTO_SETUP="${AUTO_SETUP:-1}"

TEXT=""
TEXT_FILE=""
SCRIPT_JSON=""
ENGINE="auto"
MODEL="1.7B"
VOICE_PACK=""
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
    --model) MODEL="$2"; shift 2 ;;
    --voice-pack) VOICE_PACK="$2"; shift 2 ;;
    --ref) REF="$2"; shift 2 ;;
    --ref-text) REF_TEXT="$2"; shift 2 ;;
    --emotion) EMOTION="$2"; shift 2 ;;
    --intensity) INTENSITY="$2"; shift 2 ;;
    --instruct) INSTRUCT="$2"; shift 2 ;;
    --emo-ref) EMO_REF="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    -s|--session) SESSION="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$TEXT" && -z "$TEXT_FILE" && -z "$SCRIPT_JSON" ]]; then
  echo "Usage: $0 --text \"[gentle]Hello[happy:0.85]Let's go\" [--engine auto|indextts2|cosyvoice2|qwen3] [--model 1.7B|0.6B] [--ref ref.wav] [--out ./tts_out.wav]" >&2
  exit 2
fi

cleanup() {
  if [[ "$KEEP_SESSION" != "1" ]]; then
    "$COLAB_BIN" --auth=oauth2 stop -s "$SESSION" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

echo "[server] Starting Colab ($GPU) session: $SESSION"
"$COLAB_BIN" --auth=oauth2 new --gpu "$GPU" -s "$SESSION"

if [[ "$MOUNT_DRIVE" == "1" ]]; then
  "$COLAB_BIN" --auth=oauth2 drivemount -s "$SESSION" /content/drive
fi

BOOTSTRAP_ARGS=(
  --auth=oauth2 exec -s "$SESSION" --timeout 0
  --env "REPO_SLUG=$REPO_SLUG"
  --env "DRIVE_BASE=$DRIVE_BASE"
  --env "ENGINE=$ENGINE"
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

eng = os.environ.get("ENGINE", "auto")
if eng == "auto":
    eng = "qwen3"

setup_cmd = [
    sys.executable,
    str(repo_dir / "scripts" / "setup_colab.py"),
    "--drive-base", os.environ["DRIVE_BASE"],
    "--no-cover",
    "--engines", eng,
]
if os.environ.get("AUTO_SETUP", "1") == "1":
    setup_cmd.extend(["--install-deps", "--download-models"])
else:
    setup_cmd.append("--check-only")

run_stream(setup_cmd)
PYEOF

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
"$COLAB_BIN" --auth=oauth2 exec -s "$SESSION" --timeout 0 \
  --env "TTS_ENGINE=$ENGINE" \
  --env "TTS_MODEL=$MODEL" \
  --env "TTS_VOICE_PACK=$VOICE_PACK" \
  --env "TTS_TEXT=$TEXT" \
  --env "TTS_TEXT_FILE=$REMOTE_TEXT_FILE" \
  --env "TTS_SCRIPT_JSON=$REMOTE_SCRIPT_JSON" \
  --env "TTS_REF=$REMOTE_REF" \
  --env "TTS_REF_TEXT=$REF_TEXT" \
  --env "TTS_EMOTION=$EMOTION" \
  --env "TTS_INTENSITY=$INTENSITY" \
  --env "TTS_INSTRUCT=$INSTRUCT" \
  --env "TTS_EMO_REF=$REMOTE_EMO_REF" \
  --env "TTS_OUT=$REMOTE_OUT" <<'PYEOF'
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
    "/content/colab-workflows/lib/tts_synth.py",
    "--engine", os.environ["TTS_ENGINE"],
    "--model", os.environ["TTS_MODEL"],
    "--out", os.environ["TTS_OUT"],
    "--intensity", os.environ["TTS_INTENSITY"],
]
opt_map = [
    ("TTS_VOICE_PACK", "--voice-pack"),
    ("TTS_TEXT", "--text"),
    ("TTS_TEXT_FILE", "--text-file"),
    ("TTS_SCRIPT_JSON", "--script-json"),
    ("TTS_REF", "--ref"),
    ("TTS_REF_TEXT", "--ref-text"),
    ("TTS_EMOTION", "--emotion"),
    ("TTS_INSTRUCT", "--instruct"),
    ("TTS_EMO_REF", "--emo-ref"),
]
for env_k, flag in opt_map:
    val = os.environ.get(env_k, "")
    if val:
        cmd.extend([flag, val])

run_stream(cmd)
PYEOF

mkdir -p "$(dirname "$OUT")"
"$COLAB_BIN" --auth=oauth2 download -s "$SESSION" "$REMOTE_OUT" "$OUT"
echo "[server] TTS finished and downloaded: $OUT"
