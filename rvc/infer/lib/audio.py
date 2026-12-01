import platform, os
import ffmpeg
import numpy as np
import av
from io import BytesIO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FFMPEG_PATH = os.path.join(BASE_DIR, "ffmpeg.exe")


def wav2(i, o, format):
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
        
        out, err = (
            ffmpeg.input(file, threads=0)
            .output("-", format="f32le", acodec="pcm_f32le", ac=1, ar=sr)
            .run(cmd=[FFMPEG_PATH, "-nostdin"], capture_stdout=True, capture_stderr=True, overwrite_output=True)
        )
        if err:
            print(f"ffmpeg stderr: {err.decode('utf-8', errors='ignore')}")
    except ffmpeg._run.Error as e:
        err_msg = e.stderr.decode('utf-8', errors='ignore') if e.stderr else str(e)
        raise RuntimeError(f"Failed to load audio: {err_msg}")
    except Exception as e:
        raise RuntimeError(f"Failed to load audio: {e}")

    return np.frombuffer(out, np.float32).flatten()


def clean_path(path_str):
    if platform.system() == "Windows":
        path_str = path_str.replace("/", "\\")
    return path_str.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
