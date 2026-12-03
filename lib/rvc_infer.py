# -*- coding: utf-8 -*-
"""RVC singing voice conversion wrapper for the Colab cover pipeline.

Supports two backends (--backend):
  - auto (default): tries native RVC (`rvc/` with fairseq or transformers ContentVec), falling back to `rvc-python`
  - native: uses the repository's `rvc/` source code
  - rvc-python: uses the `rvc-python` package

T4 compatibility: defaults to fp16 (Turing does not support bf16); pass --fp32 for full precision.

Usage:
    python lib/rvc_infer.py --model voice.pth --src in.wav --out out.wav \
        [--index voice.index] [--pitch 0] [--f0 rmvpe] [--index-rate 0.75] \
        [--protect 0.33] [--backend auto]
"""

import argparse
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

BASE_DIR = Path(__file__).resolve().parent.parent
RVC_ROOT = Path(os.environ.get("RVC_ROOT") or (BASE_DIR / "rvc"))


def _load_env():
    """Populate required RVC environment variables so get_index_path_from_model() never gets None."""
    env_file = RVC_ROOT / ".env"
    if env_file.exists():
        for raw in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if not k:
                continue
            if v and not os.path.isabs(v) and not v.startswith(("http", "localhost", "127.")):
                candidate = RVC_ROOT / v
                if candidate.exists():
                    v = str(candidate)
            os.environ.setdefault(k, v)

    os.environ.setdefault("weight_root", str(RVC_ROOT / "assets" / "weights"))
    os.environ.setdefault("index_root", str(RVC_ROOT / "logs"))
    os.environ.setdefault("outside_index_root", str(RVC_ROOT / "assets" / "indices"))
    os.environ.setdefault("rmvpe_root", str(RVC_ROOT / "assets" / "rmvpe"))
    os.environ.setdefault("weight_uvr5_root", str(RVC_ROOT / "assets" / "uvr5_weights"))
    os.environ.setdefault("IPEX_AVAILABLE", "0")


def _resolve_model_into_weight_root(model):
    """Ensure model lives under weight_root; returns (abs_path, target_path_in_weight_root)."""
    model_abs = Path(model).resolve()
    if not model_abs.exists():
        raise FileNotFoundError(f"RVC model not found: {model_abs}")

    weight_root = Path(os.environ["weight_root"])
    if model_abs.parent.resolve() != weight_root.resolve():
        dst = weight_root / model_abs.name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(model_abs, dst)
        return model_abs, dst
    return model_abs, model_abs


def _save_vc_output(opt, out_path):
    """Normalize vc_single output across RVC variants and resample to 44.1 kHz stereo FLOAT."""
    import librosa
    import numpy as np
    import soundfile as sf

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(opt, tuple) and len(opt) == 2:
        sr, audio = opt
        sr = int(sr)
        audio = np.asarray(audio, dtype=np.float32)
    elif isinstance(opt, (bytes, bytearray)):
        audio, sr = sf.read(io.BytesIO(opt), dtype="float32", always_2d=False)
        sr = int(sr)
    elif isinstance(opt, (str, Path)) and Path(opt).exists():
        audio, sr = sf.read(str(opt), dtype="float32", always_2d=False)
        sr = int(sr)
    else:
        raise RuntimeError(f"Unexpected RVC output type: {type(opt)}")

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.5:
        audio = audio / 32768.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak * 0.99

    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)

    if sr != 44100:
        audio = librosa.resample(
            np.ascontiguousarray(audio.T), orig_sr=sr, target_sr=44100
        ).T
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        sr = 44100

    sf.write(str(out_path), audio, sr, subtype="FLOAT")
    return sr


class NativeRVCConverter:
    """Lazy-loaded native RVC converter backed by repository `rvc/` source."""

    def __init__(self, device="cuda:0", is_half=True):
        _load_env()
        if str(RVC_ROOT) not in sys.path:
            sys.path.insert(0, str(RVC_ROOT))

        prev_cwd = os.getcwd()
        os.chdir(str(RVC_ROOT))
        try:
            from configs.config import Config
            from infer.modules.vc.modules import VC

            self.device = device
            self.is_half = bool(is_half) and device.startswith("cuda")
            self.config = Config()
            self.config.device = device
            self.config.is_half = self.is_half
            self._vc_cls = VC
            self._vc = None
        finally:
            os.chdir(prev_cwd)

    def convert(self, src, model, out, index="", pitch=0, f0="rmvpe",
                index_rate=0.75, protect=0.33, filter_radius=3, rms_mix=0.25):
        src_abs = str(Path(src).resolve())
        out_abs = str(Path(out).resolve())
        _, model_path = _resolve_model_into_weight_root(model)
        idx = ""
        if index:
            idx_path = Path(index)
            idx = str(idx_path.resolve()) if idx_path.exists() else str(idx_path.name)

        prev_cwd = os.getcwd()
        os.chdir(str(RVC_ROOT))
        try:
            if self._vc is None:
                self._vc = self._vc_cls(self.config)
            self._vc.get_vc(str(model_path.name))
            t0 = time.time()
            _, opt = self._vc.vc_single(
                0,
                src_abs,
                int(pitch),
                None,
                str(f0),
                idx,
                "",
                float(index_rate),
                int(filter_radius),
                0,
                float(rms_mix),
                float(protect),
            )
            dt = time.time() - t0
        finally:
            os.chdir(prev_cwd)

        sr = _save_vc_output(opt, out_abs)
        return {
            "backend": "native",
            "out": out_abs,
            "seconds": round(dt, 2),
            "sr": int(sr),
            "model": str(model_path.name),
        }


def _convert_with_rvc_python(src, model, out, *, device="cuda:0", index="",
                             pitch=0, f0="rmvpe", index_rate=0.75,
                             protect=0.33, filter_radius=3, rms_mix=0.25):
    """Fallback converter using rvc-python."""
    import inspect
    import soundfile as sf
    from rvc_python.infer import RVCInference

    model_abs = Path(model).resolve()
    if not model_abs.exists():
        raise FileNotFoundError(f"RVC model not found: {model_abs}")

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    rvc = RVCInference(device=device)

    load_sig = inspect.signature(rvc.load_model)
    load_kw = {}
    if index and Path(index).exists() and "index_path" in load_sig.parameters:
        load_kw["index_path"] = str(Path(index).resolve())
    rvc.load_model(str(model_abs), **load_kw)

    params_fn = getattr(rvc, "set_params", None)
    if callable(params_fn):
        params_fn(
            f0method=str(f0),
            f0up_key=int(pitch),
            index_rate=float(index_rate),
            filter_radius=int(filter_radius),
            rms_mix_rate=float(rms_mix),
            protect=float(protect),
        )

    t0 = time.time()
    rvc.infer_file(str(src), str(out))
    dt = time.time() - t0
    info = sf.info(str(out))
    return {
        "backend": "rvc-python",
        "out": str(out),
        "seconds": round(dt, 2),
        "sr": int(info.samplerate),
        "model": str(model_abs.name),
    }


def _gpu_mem_str():
    import torch

    if not torch.cuda.is_available():
        return "CPU"
    used = torch.cuda.memory_allocated() / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    return f"{used:.2f}/{total:.1f} GB"


def main():
    ap = argparse.ArgumentParser(description="RVC singing voice conversion (native + rvc-python fallback)")
    ap.add_argument("--model", required=True, help="Voice model .pth path")
    ap.add_argument("--src", required=True, help="Input dry vocal wav")
    ap.add_argument("--out", required=True, help="Output wav")
    ap.add_argument("--index", default="", help="Optional .index file")
    ap.add_argument("--pitch", type=int, default=0, help="Pitch shift in semitones")
    ap.add_argument("--f0", default="rmvpe", choices=["rmvpe", "harvest", "pm", "crepe", "fcpe"])
    ap.add_argument("--index-rate", type=float, default=0.75)
    ap.add_argument("--protect", type=float, default=0.33)
    ap.add_argument("--filter-radius", type=int, default=3)
    ap.add_argument("--rms-mix", type=float, default=0.25)
    ap.add_argument("--fp32", action="store_true", help="Force fp32 inference")
    ap.add_argument("--backend", default="auto", choices=["auto", "native", "rvc-python"],
                    help="Inference backend")
    a = ap.parse_args()

    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[rvc] device={device} torch={torch.__version__} backend={a.backend}", flush=True)
    if device.startswith("cuda"):
        print(f"[rvc] GPU={torch.cuda.get_device_name(0)}", flush=True)

    result = None
    if a.backend in ("auto", "native"):
        try:
            conv = NativeRVCConverter(device=device, is_half=not a.fp32)
            result = conv.convert(
                src=a.src, model=a.model, out=a.out, index=a.index,
                pitch=a.pitch, f0=a.f0, index_rate=a.index_rate, protect=a.protect,
                filter_radius=a.filter_radius, rms_mix=a.rms_mix,
            )
        except (ImportError, ModuleNotFoundError) as e:
            if a.backend == "native":
                raise
            print(f"[rvc] native RVC unavailable ({e}), falling back to rvc-python", flush=True)

    if result is None:
        result = _convert_with_rvc_python(
            src=a.src, model=a.model, out=a.out, device=device, index=a.index,
            pitch=a.pitch, f0=a.f0, index_rate=a.index_rate, protect=a.protect,
            filter_radius=a.filter_radius, rms_mix=a.rms_mix,
        )

    print(f"[rvc] done ({result['backend']}) {result['seconds']}s  VRAM {_gpu_mem_str()}", flush=True)
    print(json.dumps({"ok": True, **result}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
