# -*- coding: utf-8 -*-
"""Stage local cover/TTS assets into a clean Linux-compatible directory tree for Google Drive upload.

Why: Colab runs Linux, whereas local training/separation setups are often on Windows.
Uploading the entire local directory copies gigabytes of Windows `.exe` binaries and venvs
that cannot run on Colab. This script collects only cross-platform assets:
  - `.ckpt` / `.pth` / `.index` / `.wav` (models and audio)
  - `.py` / `.yaml` (source and configs)

Usage:
    python export_for_colab.py                  # Dry-run preview
    python export_for_colab.py --run            # Copy files
    python export_for_colab.py --run --with-tts # Include optional TTS reference pack
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SRC = {
    "AI-Song": Path(os.environ.get("AI_SONG_DIR", "./local_assets")),
    "RVC": Path(os.environ.get("RVC_DIR", "./local_assets/rvc")),
    "MSST": Path(os.environ.get("MSST_DIR", "./local_assets/msst")),
    "TTS": Path(os.environ.get("TTS_DIR", "./local_assets/tts")),
}
TARGET = Path(os.environ.get("COLAB_UPLOAD_DIR", "./colab-upload"))

ITEMS = [
    # Separation checkpoints + configs
    (SRC["MSST"] / "pretrain" / "MelBandRoformer_kim.ckpt", "models/MelBandRoformer_kim.ckpt"),
    (SRC["MSST"] / "pretrain" / "bs_roformer_karaoke_frazer_becruily.ckpt",
     "models/bs_roformer_karaoke_frazer_becruily.ckpt"),
    (SRC["MSST"] / "configs" / "config_vocals_mel_band_roformer_kim.yaml",
     "msst/configs/config_vocals_mel_band_roformer_kim.yaml"),
    (SRC["MSST"] / "configs" / "config_karaoke_frazer_becruily.yaml",
     "msst/configs/config_karaoke_frazer_becruily.yaml"),
    (SRC["MSST"] / "inference.py", "msst/inference.py"),
    # Custom RVC voice model (place your own .pth here)
    (SRC["RVC"] / "assets" / "weights" / "voice.pth", "rvc/assets/weights/voice.pth"),
]

TTS_ITEMS = [
    (SRC["TTS"] / "voicepack" / "custom" / "voice.json", "voicepack/custom/voice.json"),
    (SRC["TTS"] / "voicepack" / "custom" / "01.wav", "voicepack/custom/01.wav"),
]


def dir_size(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def process_items(items, target_root: Path, dry_run: bool, stats: dict):
    for src, rel in items:
        if not src.exists():
            print(f"  [MISS] {src}")
            stats["missing"] += 1
            continue
        dst = target_root / rel
        sz = dir_size(src)
        stats["total"] += sz
        stats["count"] += 1
        print(f"  {'->' if dry_run else '[OK]'} {rel}  {sz / 1024**2:.0f} MB")
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_file():
                shutil.copy2(src, dst)
            else:
                shutil.copytree(src, dst, dirs_exist_ok=True)


def main():
    ap = argparse.ArgumentParser(description="Stage Colab assets for Google Drive upload")
    ap.add_argument("--run", action="store_true", help="Copy files (default is dry-run)")
    ap.add_argument("--with-tts", action="store_true", help="Include optional TTS voicepack assets")
    a = ap.parse_args()
    dry_run = not a.run

    print("=" * 68)
    print("Colab Asset Staging" + (" (dry-run)" if dry_run else " (copying)"))
    print("=" * 68)
    print()

    stats = {"total": 0, "count": 0, "missing": 0}

    print("[Required] Models + Configs")
    process_items(ITEMS, TARGET, dry_run, stats)

    print()
    print("[Required] RVC Base Assets")
    base_assets = [
        (SRC["RVC"] / "assets" / "hubert", "rvc/assets/hubert"),
        (SRC["RVC"] / "assets" / "rmvpe", "rvc/assets/rmvpe"),
        (SRC["RVC"] / "assets" / "pretrained_v2", "rvc/assets/pretrained_v2"),
    ]
    process_items(base_assets, TARGET, dry_run, stats)

    print()
    print("[Required] RVC Source (.py)")
    rvc_src = []
    for sub in ["configs", "infer"]:
        d = SRC["RVC"] / sub
        if d.exists():
            for f in d.rglob("*.py"):
                rvc_src.append((f, "rvc" / (f.relative_to(SRC["RVC"]))))
    if rvc_src:
        print(f"    {len(rvc_src)} .py files")
        if not dry_run:
            for f, rel in rvc_src:
                dst = TARGET / str(rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
        stats["count"] += len(rvc_src)
        stats["total"] += sum(f[0].stat().st_size for f in rvc_src)
    else:
        print("    [MISS] RVC source not found")

    print()
    print("[Required] MSST Source (utils/)")
    msst_utils = SRC["MSST"] / "utils"
    if msst_utils.exists():
        py_files = list(msst_utils.rglob("*.py"))
        print(f"    {len(py_files)} .py files")
        if not dry_run:
            for f in py_files:
                dst = TARGET / "msst" / "utils" / f.relative_to(msst_utils)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
        stats["count"] += len(py_files)
        stats["total"] += sum(f.stat().st_size for f in py_files)
    else:
        print("    [MISS] MSST utils/ not found")

    if a.with_tts:
        print()
        print("[Optional] TTS Reference Audio + Voice Config")
        process_items(TTS_ITEMS, TARGET, dry_run, stats)
        print()
        print("  Note: Large TTS checkpoints (e.g. Qwen3-TTS 1.7B) are best downloaded")
        print("  directly inside Colab via scripts/setup_colab.py.")

    print()
    print("=" * 68)
    print(
        f"Total: {stats['count']} items, {stats['total'] / 1024**3:.2f} GB"
        + (f", {stats['missing']} missing" if stats["missing"] else "")
    )
    if dry_run:
        print("Dry-run only. Pass --run to copy files.")
    else:
        print(f"Output directory: {TARGET}")
        print("Next: upload the staged directory to Google Drive under AI-Song/")
    print("=" * 68)


if __name__ == "__main__":
    main()
