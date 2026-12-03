# Colab AI Cover & Multi-Engine Emotional TTS Workflows

轻量级、面向 **Google Colab Tesla T4 (16 GB)** 云算力与远程 CLI 调度（`google-colab-cli`）的 AI 翻唱与多引擎真实情绪语音合成工作流仓库。

> **推荐算力与使用须知**
> - **推荐硬件**：**Google Colab Tesla T4（16 GB VRAM，Turing 架构 `cc=7.5`）**，工作流已针对 T4 的 `fp16` / `fp32` 与 PyTorch `sdpa` 做好兼容适配，无需 `bf16` 或 `flash-attn`。
> - **不含个人音色文件**：本仓库**不附带**任何个人音色包、参考干声或已训练的 RVC 模型权重（`.pth` / `.index` / `.wav`）。如需使用，请自行寻找公开合规音色或使用自己的素材训练后放入对应目录。

## 核心特性

- **AI 翻唱流水线（S1 ~ S6）**：
  - **S1 人声/伴奏分离**：基于 MSST `MelBandRoformer`
  - **S2 主唱/和声分离**：基于 MSST `BS-RoFormer`（可选 `--no-karaoke` 跳过或 `--vocals-only` 纯清唱）
  - **S3 整曲移调**：基于 `pedalboard.PitchShift`
  - **S4 RVC 歌声换声**：支持 Python 3.12+ / 3.13 **无 `fairseq` 原生推理**（自动通过 `transformers` 加载 `lengyue233/content-vec-best` 并严格重映射 `weight_norm` 参数，同时保留 `rvc-python` 回退）
  - **S5 / S6 混音母带与客观验收**：三轨对齐（44.1 kHz）、分频压缩、split-band 去齿音、并联混响、`-14 LUFS` 归一化，以及 5 项技术指标自动验收（`master.verify.json`）
- **多引擎真实情绪语音合成（TTS）**：
  - 统一封装 **`IndexTTS-2`**、**`CosyVoice2-0.5B`** 与 **`Qwen3-TTS-12Hz-1.7B`**
  - 支持台本级行内情绪分段（如 `[温柔] ... [开心:0.85] ... [laughter]`）、文本文件与结构化 JSON 台本
- **云端执行与低带宽优化**：
  - 支持直接传入音频 URL 在 Colab 云端拉取，并可导出 320k MP3（`--out-mp3`）以减少回传流量
  - 提供配套调度脚本，执行完毕后自动 `colab stop` 释放 GPU 会话

---

## 目录结构

| 路径 | 职责 |
|---|---|
| `pipeline.py` | **总入口**：AI 翻唱（S1~S6）与 TTS 分支，支持 URL 拉取与 320k MP3 导出 |
| `lib/rvc_infer.py` | **RVC 换声封装**：支持 `native`（无 `fairseq`）与 `rvc-python` 回退，统一输出 44.1 kHz 浮点音频 |
| `lib/tts_synth.py` | **多引擎情绪 TTS**：统一支持 `indextts2` / `cosyvoice2` / `qwen3` 与分段情绪切换 |
| `lib/mix.py`, `lib/mix_master.py`, `lib/verify_mix.py`, `lib/vocals_only.py` | 混音母带链与五项技术指标验收 |
| `msst/` & `rvc/` | 精简后的纯 Python/YAML/JSON 源码与配置（不含大体积模型权重） |
| `scripts/setup_colab.py` | Colab 环境初始化：依赖安装与 HuggingFace 模型拉取 |
| `scripts/colab_run_cover.sh`, `scripts/colab_run_tts.sh` | 通过 `google-colab-cli` 远程启动 T4、流式执行并自动停机回收 |
| `notebooks/` | 交互式调试笔记本（`1_setup.ipynb`, `2_cover.ipynb`, `3_tts.ipynb`） |

---

## 快速开始

### 1. 环境初始化（Colab 云端）

```bash
python scripts/setup_colab.py --install-deps --download-models --engines indextts2,cosyvoice2,qwen3
```

> 请自行准备或训练 RVC `.pth`（及可选 `.index`）音色模型并放入 `models/` 或 `rvc/assets/weights/`，MSST 分离权重放入 `models/`。

### 2. AI 翻唱（S1 ~ S6）

```bash
# 支持本地音频或云端 URL，自动定位副歌并导出 320k MP3
python pipeline.py \
  --song "https://example.com/song.mp3" \
  --model your_voice.pth \
  --chorus --chorus-seconds 55 \
  --fp32 --rvc-backend native \
  --out ./cover_out --out-mp3
```

### 3. 真实情绪语音合成（TTS）

```bash
# 需自行在 voicepack/<name>/ 下准备参考音频与 voice.json，或直接用 --ref 指定参考音频
python lib/tts_synth.py \
  --engine auto \
  --voice-pack your_voice \
  --text "[温柔] 没关系，下次注意就好。[开心:0.85] 我们走吧[laughter]！" \
  --out ./tts_out.wav
```

### 4. 远程 CLI 自动化调度（可选）

配合 [`google-colab-cli`](https://github.com/googlecolab/colab-cli) 在无头服务器上调度 Colab T4（`colab_run_cover.sh` / `colab_run_tts.sh` 内置 15s 心跳保活与退出自动 `colab stop`）：

```bash
export GITHUB_PAT="github_pat_xxx"   # 仅需当前仓库只读权限

bash scripts/colab_run_cover.sh \
  --song "./song.mp3" \
  --model your_voice.pth \
  --chorus \
  --out ./cover_master.mp3
```

---

## License

本项目基于 [MIT License](LICENSE) 开源。
