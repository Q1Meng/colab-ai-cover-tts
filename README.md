# Colab AI 翻唱 + 多引擎真实情绪语音合成工作流

为 **本地编写推送 GitHub (`Q1Meng/1`) + 腾讯云 `agy` / `colab-cli` 远程调度 + Colab T4 (16 GB) 云端执行 + Google Drive 模型缓存** 设计的轻量工作流仓库。

---

## 目录结构

| 路径 | 职责 |
|---|---|
| `pipeline.py` | **总入口**：AI 翻唱六阶段（S1~S6）与 TTS 分支，支持云端 URL 拉取与 320k MP3 导出 |
| `lib/tts_synth.py` | **多引擎真实情绪 TTS**：统一支持 `indextts2` / `cosyvoice2` / `qwen3` 与剧本级分段情绪切换 |
| `lib/rvc_infer.py` | **RVC 歌声换声**：支持 `native` 与 `rvc-python` 自动回退（解决 Colab Py3.12 `fairseq` 依赖问题） |
| `lib/mix.py`, `mix_master.py`, `verify_mix.py`, `vocals_only.py` | 混音母带链与五项技术验收 |
| `msst/` & `rvc/` | 纯 Python/JSON 源码与配置（不含大体积权重与 Windows 二进制） |
| `voicepack/nene/` | 宁宁参考音色样本（`01.wav` + `voice.json`） |
| `scripts/setup_colab.py` | Colab 一键环境初始化：挂载 Drive 软链、装依赖、从 HuggingFace 云端拉取模型 |
| `scripts/colab_run_tts.sh` | 腾讯云一键跑 TTS 并自动停机回收 GPU |
| `scripts/colab_run_cover.sh` | 腾讯云一键跑 AI 翻唱（3M 带宽优化 + 自动停机） |
| `notebooks/` | 交互式调试备用笔记本（`1_setup.ipynb`, `2_cover.ipynb`, `3_tts.ipynb`） |

---

## 1. 首次初始化（在 Colab 云端执行一次）

所有公开大模型全部由 Colab 直接从 HuggingFace 拉进你的 Google Drive（`/content/drive/MyDrive/AI-Song/models/`），**不占用你服务器 3M 上行**：

```bash
python scripts/setup_colab.py --install-deps --download-models --engines indextts2,cosyvoice2,qwen3
```

> 私有模型 `dafeiyu.pth`（55 MB）及 MSST 分离权重请放入 Google Drive 的 `AI-Song/models/` 目录（`rvc` 底座模型放入 `AI-Song/rvc/assets/`）。

---

## 2. 真实情绪语音合成（TTS）

支持三种引擎（`--engine auto|indextts2|cosyvoice2|qwen3`）：
- **`indextts2`**：音色与情感解耦，支持 8 维情感向量、强度系数 `--intensity`（`emo_alpha`）、外部情绪参考音频 `--emo-ref` 与自由文本情感解析。
- **`cosyvoice2`**：0.5B 超轻量，原生支持 `[laughter]`（笑声）、`[breath]`（呼吸换气）等拟声标签与自然语言 `instruct2` 控制。
- **`qwen3`**：`Qwen3-TTS-12Hz-1.7B-Base`，支持音色特征缓存与 `voice.json` 多情绪参考音频池。

### 行内分段情绪台本示例

```bash
python lib/tts_synth.py \
  --engine auto \
  --voice-pack nene \
  --text "[温柔] 没关系，下次注意就好。[开心:0.85] 我们走吧[laughter]！" \
  --out out.wav
```

也支持 `--text-file script.txt` 和 `--script-json script.json`（每段可单独指定 `emotion`、`intensity`、`instruct`、`emo_ref`）。

---

## 3. AI 翻唱（S1~S6）

1. **S1**：MSST `mel_band_roformer` 人声/伴奏分离
2. **S2**：MSST `bs_roformer` 主唱/和声分离
3. **S3**：整曲移调（`pedalboard`）
4. **S4**：RVC 换声（`--rvc-backend auto`，缺少 `fairseq` 时自动切 `rvc-python`）
5. **S5/S6**：三轨母带混音与五项技术指标验收

```bash
# 支持直接传 URL，在 Colab 云端拉取音频，并导出 320k MP3 方便回传
python pipeline.py \
  --song "https://example.com/song.mp3" \
  --model dafeiyu.pth \
  --chorus --out work --out-mp3
```

---

## 4. 腾讯云服务器一键调度（配合 `colab-cli` 与 `agy`）

私有仓库由 Colab 拉取时，请在腾讯云提前设置一个只有当前仓库 **Read-only (`Contents`)** 权限的 `GITHUB_PAT` 环境变量：

```bash
export GITHUB_PAT="github_pat_xxx"

# 一键语音合成（跑完自动 colab stop 释放 T4）
bash scripts/colab_run_tts.sh \
  --engine cosyvoice2 \
  --voice-pack nene \
  --text "[温柔] 今天辛苦啦，[开心:0.9] 晚上一起去吃好吃的吧[laughter]！" \
  --out ./tts_out.wav

# 一键翻唱（支持 URL 或本地音频，>10MB 自动转 320k MP3 再传）
bash scripts/colab_run_cover.sh \
  --song "./song.mp3" \
  --model dafeiyu.pth \
  --chorus \
  --out ./cover_master.mp3
```
