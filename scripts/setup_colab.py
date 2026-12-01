# -*- coding: utf-8 -*-
"""Colab 云端一次性环境初始化脚本

职责：
  1. 检查 GPU / 显存 / Compute Capability（提示 T4 fp16 + sdpa 约束）
  2. 初始化 Google Drive 目录并将 models/ 与 rvc/assets/ 软链到工作目录
  3. 按需安装依赖（绝不覆盖 Colab 原生 CUDA PyTorch）
  4. 按需从 HuggingFace 直接下载公开 TTS 模型到 Google Drive（不占用服务器 3M 上行）
  5. 输出翻唱与 TTS 模型完整性自检报告

用法：
    python scripts/setup_colab.py --install-deps --download-models --engines indextts2,cosyvoice2,qwen3
    python scripts/setup_colab.py --check-only
"""

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

DEFAULT_DRIVE_BASE = "/content/drive/MyDrive/AI-Song"
REPO_ROOT = Path(__file__).resolve().parent.parent

BASE_PACKAGES = [
    "soundfile",
    "librosa",
    "pedalboard",
    "pyloudnorm",
    "ml_collections",
    "omegaconf",
    "einops",
    "rotary_embedding_torch",
    "beartype",
    "timm",
    "segmentation_models_pytorch",
    "huggingface_hub",
    "loralib",
    "hyper-connections",
    "yt-dlp",
    "faiss-cpu",
    "rvc-python",
]

HF_TTS_MODELS = {
    "indextts2": ("IndexTeam/IndexTTS-2", "models/IndexTTS-2"),
    "cosyvoice2": ("FunAudioLLM/CosyVoice2-0.5B", "models/CosyVoice2-0.5B"),
    "qwen3": ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "models/Qwen3-TTS-12Hz-1.7B-Base"),
}


def run_cmd(cmd, *, allow_fail=False):
    print(f"[setup] $ {' '.join(str(x) for x in cmd)}", flush=True)
    proc = subprocess.Popen(
        [str(x) for x in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0 and not allow_fail:
        raise RuntimeError(f"命令失败 (exit={rc}): {' '.join(str(x) for x in cmd)}")
    return rc == 0


def check_gpu():
    try:
        import torch
    except ImportError:
        print("[gpu] 未安装 torch，跳过 GPU 检测")
        return

    print(f"[gpu] torch={torch.__version__}, cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / 1024**3
        print(f"[gpu] name={props.name}, vram={vram:.1f} GB, cc={props.major}.{props.minor}")
        if props.major == 7 and props.minor == 5:
            print("[gpu] 检测到 Turing (T4) 架构：强制使用 fp16 与 sdpa（不支持 bf16 / flash-attn）")


def ensure_drive_links(drive_base: Path, work_dir: Path):
    drive_root = drive_base.parent
    if not drive_root.exists():
        print(f"[drive] 未检测到挂载路径 {drive_root}，跳过软链创建（仅本地检查）")
        return False

    for rel in (
        "models",
        "rvc/assets/weights",
        "rvc/assets/indices",
        "rvc/assets/hubert",
        "rvc/assets/rmvpe",
        "rvc/assets/pretrained_v2",
        "in",
        "out",
    ):
        (drive_base / rel).mkdir(parents=True, exist_ok=True)

    links = [
        (work_dir / "models", drive_base / "models"),
        (work_dir / "rvc" / "assets", drive_base / "rvc" / "assets"),
    ]
    for link_path, target in links:
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.is_symlink():
            if link_path.resolve() == target.resolve():
                continue
            link_path.unlink()
        elif link_path.exists():
            print(f"[drive] 保留已有目录（未覆盖为软链）: {link_path}")
            continue
        os.symlink(str(target), str(link_path))
        print(f"[drive] 软链已建立: {link_path} -> {target}")
    return True


def install_deps(engines, with_cover=True):
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    if with_cover:
        run_cmd([*pip, *BASE_PACKAGES], allow_fail=True)
    else:
        run_cmd([*pip, "soundfile", "huggingface_hub"], allow_fail=False)

    deps_dir = Path("/content/deps")
    deps_dir.mkdir(parents=True, exist_ok=True)

    if "qwen3" in engines:
        run_cmd([*pip, "qwen-tts"], allow_fail=False)

    if "indextts2" in engines:
        idx_dir = deps_dir / "index-tts"
        if not idx_dir.exists():
            run_cmd(["git", "clone", "--depth", "1", "https://github.com/index-tts/index-tts.git", str(idx_dir)], allow_fail=False)
        if (idx_dir / "requirements.txt").exists():
            run_cmd([*pip, "-r", str(idx_dir / "requirements.txt")], allow_fail=False)
        elif idx_dir.exists():
            run_cmd([*pip, "-e", str(idx_dir), "--no-deps"], allow_fail=False)

    if "cosyvoice2" in engines:
        cosy_dir = deps_dir / "CosyVoice"
        if not cosy_dir.exists():
            run_cmd(["git", "clone", "--recursive", "--depth", "1", "https://github.com/FunAudioLLM/CosyVoice.git", str(cosy_dir)], allow_fail=False)
        if (cosy_dir / "requirements.txt").exists():
            run_cmd([*pip, "-r", str(cosy_dir / "requirements.txt")], allow_fail=False)


def download_models(drive_base: Path, work_dir: Path, engines):
    from huggingface_hub import snapshot_download

    target_root = drive_base if drive_base.parent.exists() else work_dir
    for eng in engines:
        if eng not in HF_TTS_MODELS:
            continue
        repo_id, rel_dir = HF_TTS_MODELS[eng]
        local_dir = target_root / rel_dir
        if local_dir.exists() and _dir_size_mb(local_dir) > 10.0:
            print(f"[hf] 模型已缓存，跳过下载: {local_dir} ({_dir_size_mb(local_dir):.1f} MB)", flush=True)
            continue
        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"[hf] 开始下载 {repo_id} -> {local_dir}", flush=True)
        done = threading.Event()

        def _beat():
            while not done.wait(15.0):
                print(f"[hf] downloading {repo_id}...", flush=True)

        t = threading.Thread(target=_beat, daemon=True)
        t.start()
        try:
            snapshot_download(repo_id=repo_id, local_dir=str(local_dir))
        finally:
            done.set()
        print(f"[hf] 完成 {repo_id}", flush=True)


def _dir_size_mb(p: Path):
    if not p.exists():
        return 0.0
    if p.is_file():
        return p.stat().st_size / 1024**2
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1024**2


def print_health_report(drive_base: Path, work_dir: Path, engines, with_cover=True):
    root = drive_base if drive_base.parent.exists() else work_dir
    print("\n" + "=" * 60)
    print(f"模型检查根目录: {root}")
    print("=" * 60)

    checks = []
    if with_cover:
        checks.extend([
            ("models/MelBandRoformer_kim.ckpt", "S1 人声分离 (公开 MSST 权重)"),
            ("models/bs_roformer_karaoke_frazer_becruily.ckpt", "S2 主唱和声分离 (公开 MSST 权重)"),
            ("models/dafeiyu.pth", "RVC 私有音色权重 (55MB，需自行上传到 Drive)"),
            ("rvc/assets/hubert", "RVC HuBERT 特征提取"),
            ("rvc/assets/rmvpe", "RVC RMVPE 音高提取"),
            ("rvc/assets/pretrained_v2", "RVC 预训练底模"),
        ])

    for eng in engines:
        if eng in HF_TTS_MODELS:
            repo_id, rel_dir = HF_TTS_MODELS[eng]
            checks.append((rel_dir, f"TTS 引擎 {eng} ({repo_id})"))

    for rel, desc in checks:
        p = root / rel
        if p.exists() and (_dir_size_mb(p) > 0):
            print(f"OK    {rel:<48} {_dir_size_mb(p):7.1f} MB  ({desc})")
        else:
            print(f"MISS  {rel:<48}       - MB  ({desc})")
    print("=" * 60)


def main():
    ap = argparse.ArgumentParser(description="Colab 翻唱与 TTS 一键环境准备脚本")
    ap.add_argument("--drive-base", default=DEFAULT_DRIVE_BASE, help="Google Drive 持久目录")
    ap.add_argument("--work-dir", default=str(REPO_ROOT), help="仓库工作目录")
    ap.add_argument("--engines", default="indextts2,cosyvoice2,qwen3", help="逗号分隔的 TTS 引擎列表")
    ap.add_argument("--no-cover", action="store_true", help="跳过翻唱依赖与模型检查")
    ap.add_argument("--install-deps", action="store_true", help="安装缺失 Python 依赖")
    ap.add_argument("--download-models", action="store_true", help="云端下载选定 TTS 模型到 Drive")
    ap.add_argument("--check-only", action="store_true", help="仅检查 GPU 与模型现状")
    a = ap.parse_args()

    drive_base = Path(a.drive_base)
    work_dir = Path(a.work_dir).resolve()
    engines = [x.strip() for x in a.engines.split(",") if x.strip()]
    with_cover = not a.no_cover

    check_gpu()
    ensure_drive_links(drive_base, work_dir)

    if not a.check_only:
        if a.install_deps:
            install_deps(engines, with_cover=with_cover)
        if a.download_models:
            download_models(drive_base, work_dir, engines)

    print_health_report(drive_base, work_dir, engines, with_cover=with_cover)


if __name__ == "__main__":
    main()
