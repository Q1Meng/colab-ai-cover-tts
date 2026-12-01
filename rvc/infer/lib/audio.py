import os
import platform
import shutil
import subprocess
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _resolve_ffmpeg():
    """Find ffmpeg binary cross-platform (PATH first, Windows local fallback)."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    win_bin = os.path.join(BASE_DIR, "ffmpeg.exe")
    if os.path.exists(win_bin):
        return win_bin
    raise RuntimeError("找不到 ffmpeg 可执行文件，请先安装 ffmpeg")


def wav2(i, o, format):
    import av

    inp = av.open(i, "rb")
    if format == "m4a":
        format = "mp4"
    out = av.open(o, "wb", format=format)
    if format == "ogg":
        format = "libvorbis"
    if format == "mp4":
        format = "aac"

    ostream = out.add_stream(format)

    for frame in inp.decode(audio=0):
        for p in ostream.encode(frame):
            out.mux(p)

    for p in ostream.encode(None):
        out.mux(p)

    out.close()
    inp.close()


def load_audio(file, sr):
    if not file:
        raise RuntimeError("未选择音频文件，请上传音频后再试")

    try:
        file = clean_path(file)
        if not file:
            raise RuntimeError("音频文件路径无效")

        ffmpeg_bin = _resolve_ffmpeg()
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-nostdin",
                "-threads",
                "0",
                "-i",
                file,
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                str(sr),
                "-",
            ],
            capture_output=True,
        )
        if proc.returncode != 0:
            err_msg = proc.stderr.decode("utf-8", errors="ignore") if proc.stderr else f"exit {proc.returncode}"
            raise RuntimeError(f"Failed to load audio: {err_msg}")
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Failed to load audio: {e}")

    return np.frombuffer(proc.stdout, np.float32).flatten()


def clean_path(path_str):
    if platform.system() == "Windows":
        path_str = path_str.replace("/", "\\")
    return path_str.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
