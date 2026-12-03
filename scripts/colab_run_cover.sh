#!/usr/bin/env bash
set -euo pipefail

# Remote Colab T4 runner for the AI cover pipeline (S1-S6):
# - Fetches http(s) --song URLs directly inside Colab to save upload bandwidth
# - Compresses local audio >10MB to 320k MP3 via ffmpeg before uploading
# - Streams Python execution over colab exec (--timeout 0) with 15s keepalive heartbeats
# - Automatically stops the Colab GPU session on exit via trap

COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"

REPO_SLUG="${REPO_SLUG:-Q1Meng/colab-ai-cover-tts.git}"
DRIVE_BASE="${DRIVE_BASE:-/content/drive/MyDrive/AI-Song}"
GPU="${GPU:-T4}"
SESSION="${SESSION:-cover-$(date +%H%M%S)}"
KEEP_SESSION="${KEEP_SESSION:-0}"
MOUNT_DRIVE="${MOUNT_DRIVE:-0}"
AUTO_SETUP="${AUTO_SETUP:-1}"

SONG=""
MODEL="voice.pth"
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
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$SONG" ]]; then
  echo "Usage: $0 --song <local_audio_or_url> [--model voice.pth] [--chorus] [--out ./cover_master.mp3]" >&2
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

echo "[server] Starting Colab ($GPU) session: $SESSION"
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
    echo "Local audio not found: $SONG" >&2
    exit 2
  fi
  SIZE_BYTES=$(wc -c < "$SONG")
  UPLOAD_SRC="$SONG"
  if (( SIZE_BYTES > 10485760 )) && command -v ffmpeg >/dev/null 2>&1; then
    TMP_MP3="/tmp/colab_upload_$(date +%s).mp3"
    echo "[server] Audio > 10MB; transcoding to 320k MP3 before upload..."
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
echo "[server] Cover finished and downloaded: $OUT"
