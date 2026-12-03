# -*- coding: utf-8 -*-
"""把本地翻唱素材整理成「可直接上传 Drive」的目录树。

为什么需要它：Colab 上跑 Linux，而本地开发机常见为 Windows。直接把整个本地项目传上去
会带上几十 GB 的 venv 和 .exe —— 那些在 Linux 上完全用不了，白占 Drive 空间
和上传时间。

这里只挑「平台无关」的东西：
  · .ckpt / .pth / .index / .wav  ← 模型和数据，跨平台通用
  · .py / .yaml                   ← 代码和配置
  · 跳过：env/、runtime/python.exe、*.dll、*.pyd、__pycache__

用法：
    python export_for_colab.py                  # 只预览
    python export_for_colab.py --run            # 真拷
    python export_for_colab.py --run --with-tts # 连 TTS 模型一起（+3.4 GB）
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

源 = {
    "AI-Song": Path(os.environ.get("AI_SONG_DIR", "./local_assets")),
    "RVC": Path(os.environ.get("RVC_DIR", "./local_assets/rvc")),
    "MSST": Path(os.environ.get("MSST_DIR", "./local_assets/msst")),
    "TTS": Path(os.environ.get("TTS_DIR", "./local_assets/tts")),
}
目标 = Path(os.environ.get("COLAB_UPLOAD_DIR", "./colab-upload"))

# ── 要拷的文件（相对各自的源根）──
清单 = [
    # 分离模型 + 配置
    (源["MSST"] / "pretrain" / "MelBandRoformer_kim.ckpt", "models/MelBandRoformer_kim.ckpt"),
    (源["MSST"] / "pretrain" / "bs_roformer_karaoke_frazer_becruily.ckpt",
     "models/bs_roformer_karaoke_frazer_becruily.ckpt"),
    (源["MSST"] / "configs" / "config_vocals_mel_band_roformer_kim.yaml",
     "msst/configs/config_vocals_mel_band_roformer_kim.yaml"),
    (源["MSST"] / "configs" / "config_karaoke_frazer_becruily.yaml",
     "msst/configs/config_karaoke_frazer_becruily.yaml"),
    (源["MSST"] / "inference.py", "msst/inference.py"),
    # RVC 音色 + 基础模型
    (源["RVC"] / "assets" / "weights" / "dafeiyu.pth", "rvc/assets/weights/dafeiyu.pth"),
]

# TTS 模型（可选）
TTS清单 = [
    (源["TTS"] / "voices" / "nene-qwen3" / "voice.json", "voicepack/nene/voice.json"),
    (源["TTS"] / "voicepack" / "nene" / "01.wav", "voicepack/nene/01.wav"),
]


def 目录大小(p):
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def 处理(条们, 目标根, 干跑, 统计):
    for src, rel in 条们:
        if not src.exists():
            print(f"  ❌ 缺: {src}")
            统计["缺"] += 1
            continue
        dst = 目标根 / rel
        sz = 目录大小(src)
        统计["总"] += sz
        统计["个数"] += 1
        print(f"  {'→' if 干跑 else '✅'} {rel}  {sz/1024**2:.0f} MB")
        if not 干跑:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_file():
                shutil.copy2(src, dst)
            else:
                shutil.copytree(src, dst, dirs_exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="真拷（默认只预览）")
    ap.add_argument("--with-tts", action="store_true", help="连 TTS 模型一起")
    a = ap.parse_args()
    干跑 = not a.run

    print("=" * 68)
    print("Colab 素材导出" + ("（预览，不拷）" if 干跑 else "（真拷）"))
    print("=" * 68)
    print()

    统计 = {"总": 0, "个数": 0, "缺": 0}

    print("【必需】模型 + 配置")
    处理(清单, 目标, 干跑, 统计)

    print()
    print("【必需】RVC 基础模型（目录）")
    基础 = [
        (源["RVC"] / "assets" / "hubert", "rvc/assets/hubert"),
        (源["RVC"] / "assets" / "rmvpe", "rvc/assets/rmvpe"),
        (源["RVC"] / "assets" / "pretrained_v2", "rvc/assets/pretrained_v2"),
    ]
    处理(基础, 目标, 干跑, 统计)

    print()
    print("【必需】RVC 源码（.py 与 configs）")
    源码 = []
    for 子 in ["configs", "infer"]:
        d = 源["RVC"] / 子
        if d.exists():
            for f in d.rglob("*.py"):
                源码.append((f, "rvc" / (f.relative_to(源["RVC"]))))
    if 源码:
        print(f"    {len(源码)} 个 .py")
        if not 干跑:
            for f, rel in 源码:
                dst = 目标 / str(rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
        统计["个数"] += len(源码)
        统计["总"] += sum(f[0].stat().st_size for f in 源码)
    else:
        print("    ❌ 没找到 RVC 源码")

    print()
    print("【必需】MSST 代码（utils/）")
    msst_utils = 源["MSST"] / "utils"
    if msst_utils.exists():
        py们 = list(msst_utils.rglob("*.py"))
        print(f"    {len(py们)} 个 .py")
        if not 干跑:
            for f in py们:
                dst = 目标 / "msst" / "utils" / f.relative_to(msst_utils)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
        统计["个数"] += len(py们)
        统计["总"] += sum(f.stat().st_size for f in py们)
    else:
        print("    ❌ 没找到 utils/")

    if a.with_tts:
        print()
        print("【可选】TTS 参考音 + 音色配置")
        处理(TTS清单, 目标, 干跑, 统计)
        print()
        print("  ⚠️ Qwen3-TTS 1.7B 模型（3.4 GB）不在这里拷 ——")
        print("     建议在 Colab 里直接下载（配了 hf-mirror 镜像时更快）：")
        print("       from huggingface_hub import snapshot_download")
        print("       snapshot_download('Qwen/Qwen3-TTS-12Hz-1.7B-Base',")
        print("           local_dir='/content/drive/MyDrive/AI-Song/models/Qwen3-TTS-12Hz-1.7B-Base')")

    print()
    print("=" * 68)
    print(f"合计 {统计['个数']} 项，{统计['总']/1024**3:.2f} GB" + (f"，缺 {统计['缺']} 项" if 统计["缺"] else ""))
    if 干跑:
        print("这是预览。加 --run 才真拷。")
    else:
        print(f"输出目录: {目标}")
        print()
        print("下一步：把整个 colab-upload/ 上传到 Drive 的 AI-Song/ 下")
    print("=" * 68)


if __name__ == "__main__":
    main()
