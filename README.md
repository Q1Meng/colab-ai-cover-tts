# Colab AI Cover & Multi-Engine Emotional TTS Workflows

A lightweight workflow repository for **AI song cover generation (S1–S6)** and **multi-engine emotional TTS**, optimized for **Google Colab Tesla T4 (16 GB VRAM)** and headless remote scheduling via `google-colab-cli`.

> **Recommended Compute & Asset Notice**
> - **Recommended GPU**: **Google Colab Tesla T4 (16 GB VRAM, Turing `cc=7.5`)**. The workflows are tuned for T4 (`fp16` / `fp32` + PyTorch `sdpa`), requiring no `bf16` or `flash-attn`.
> - **No Personal Voice Packs Included**: This repository **does not ship** any personal voice packs, reference audio, or trained RVC weights (`.pth` / `.index` / `.wav`). Please bring or train your own voice assets.

---

## Key Features

- **6-Stage AI Cover Pipeline (`S1`–`S6`)**:
  - **S1 Vocal / Instrumental Separation**: MSST `MelBandRoformer`
  - **S2 Lead / Backing Vocal Separation**: MSST `BS-RoFormer` (optional `--no-karaoke` or `--vocals-only`)
  - **S3 Key / Pitch Shift**: `pedalboard.PitchShift`
  - **S4 RVC Voice Conversion**: Supports **fairseq-free native RVC on Python 3.12+ / 3.13** (loads `lengyue233/content-vec-best` via `transformers` with strict `weight_norm` key remapping, plus `rvc-python` fallback)
  - **S5 / S6 Mixing, Mastering & QA**: 44.1 kHz track alignment, split-band de-esser, parallel reverb, `-14 LUFS` normalization, and 5-point technical verification (`master.verify.json`)
- **Multi-Engine Emotional TTS**:
  - Unified wrapper for **`IndexTTS-2`**, **`CosyVoice2-0.5B`**, and **`Qwen3-TTS-12Hz-1.7B`**
  - Supports inline segment emotion tags (e.g. `[gentle] ... [happy:0.85] ... [laughter]`), text files, and structured JSON scripts
- **Cloud-First & Low-Bandwidth Friendly**:
  - Supports direct audio URLs fetched inside Colab and 320k MP3 export (`--out-mp3`)
  - Includes headless shell runners with 15s keepalive heartbeats and automatic `colab stop` cleanup

---

## Repository Structure

| Path | Purpose |
|---|---|
| `pipeline.py` | **Main entry point**: AI cover (`S1`–`S6`) and TTS branches with URL fetch and 320k MP3 export |
| `lib/rvc_infer.py` | **RVC inference wrapper**: `native` (fairseq-free) and `rvc-python` fallback, 44.1 kHz float WAV output |
| `lib/tts_synth.py` | **Multi-engine emotional TTS**: unified `indextts2` / `cosyvoice2` / `qwen3` runner with clause-level emotion control |
| `lib/mix.py`, `lib/mix_master.py`, `lib/verify_mix.py`, `lib/vocals_only.py` | Mixing/mastering chain and 5-point technical QA |
| `msst/` & `rvc/` | Trimmed Python/YAML/JSON source and configs (large checkpoints excluded) |
| `scripts/setup_colab.py` | Colab environment setup: dependency installation and HuggingFace model caching |
| `scripts/colab_run_cover.sh`, `scripts/colab_run_tts.sh` | Remote T4 runners via `google-colab-cli` with streaming logs and automatic shutdown |
| `notebooks/` | Interactive Colab notebooks (`1_setup.ipynb`, `2_cover.ipynb`, `3_tts.ipynb`) |

---

## Quick Start

### 1. Environment Setup (on Google Colab)

```bash
python scripts/setup_colab.py --install-deps --download-models --engines indextts2,cosyvoice2,qwen3
```

> Place your own RVC `.pth` (and optional `.index`) voice model in `models/` or `rvc/assets/weights/`, and MSST checkpoints in `models/`.

### 2. AI Cover (`S1`–`S6`)

```bash
# Supports local audio or a direct URL, auto-detects chorus, and exports 320k MP3
python pipeline.py \
  --song "https://example.com/song.mp3" \
  --model your_voice.pth \
  --chorus --chorus-seconds 55 \
  --fp32 --rvc-backend native \
  --out ./cover_out --out-mp3
```

### 3. Emotional TTS

```bash
# Provide your own reference audio via --ref or a custom voicepack directory
python lib/tts_synth.py \
  --engine auto \
  --ref ./your_ref.wav \
  --text "[gentle] It's okay, take your time. [happy:0.85] Let's go[laughter]!" \
  --out ./tts_out.wav
```

### 4. Headless Remote Scheduling via `google-colab-cli` (Optional)

```bash
export GITHUB_PAT="github_pat_xxx"   # Optional for private forks (read-only Contents)

bash scripts/colab_run_cover.sh \
  --song "./song.mp3" \
  --model your_voice.pth \
  --chorus \
  --out ./cover_master.mp3
```

---

## License

Released under the [MIT License](LICENSE).
