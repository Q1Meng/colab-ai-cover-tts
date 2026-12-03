# -*- coding: utf-8 -*-
"""Colab Emotional TTS Workflow — Unified Multi-Engine Runner (IndexTTS2 / CosyVoice2 / Qwen3-TTS).

Features:
  1. Unified entry point (--engine auto|indextts2|cosyvoice2|qwen3):
     - indextts2: speaker/emotion disentanglement with 8-dim emo_vector, emo_alpha, or emo_ref
     - cosyvoice2: lightweight 0.5B model with [laughter]/[breath] tags and natural-language instruct2
     - qwen3: 1.7B-Base/CustomVoice with instruct control, prompt caching, and emotion reference pools
  2. Clause-level emotion switching:
     Supports inline tags like `[gentle] No worries. [happy:0.85] Let's go[laughter]!`
     and `--script-json` structured scripts with punctuation-aware pauses.
  3. Optional voice pack loading (--voice-pack <name>):
     Reads `<BASE>/voicepack/<name>/voice.json` if present, or pass `--ref` directly.

Usage:
    python lib/tts_synth.py --text "[gentle] Hello. [happy:0.85] Nice to meet you[laughter]!" \
        --ref ref.wav --engine auto --out out.wav
"""

import argparse
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(os.environ.get("COVER_BASE") or Path(__file__).resolve().parent.parent)

# CosyVoice2 native paralinguistic tags (kept inline in text, not treated as emotion headers)
PARALINGUISTIC_TAGS = {"laughter", "breath", "sigh", "cough", "gasp"}

# IndexTTS2 8-dim emotion vector order:
# [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
EMOTION_VECTORS = {
    "happy": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "laugh": [0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "excited": [0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.35, 0.0],
    "angry": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "furious": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "impatient": [0.0, 0.7, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0],
    "sad": [0.0, 0.0, 1.0, 0.0, 0.0, 0.3, 0.0, 0.0],
    "sorrow": [0.0, 0.0, 1.0, 0.0, 0.0, 0.35, 0.0, 0.0],
    "aggrieved": [0.0, 0.0, 0.75, 0.15, 0.0, 0.45, 0.0, 0.0],
    "afraid": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 0.0],
    "nervous": [0.0, 0.0, 0.0, 0.75, 0.0, 0.0, 0.1, 0.0],
    "disgusted": [0.0, 0.15, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    "contempt": [0.0, 0.1, 0.0, 0.0, 0.85, 0.0, 0.0, 0.0],
    "perfunctory": [0.0, 0.0, 0.0, 0.0, 0.4, 0.2, 0.0, 0.4],
    "melancholic": [0.0, 0.0, 0.35, 0.0, 0.0, 1.0, 0.0, 0.0],
    "sigh": [0.0, 0.0, 0.25, 0.0, 0.0, 0.85, 0.0, 0.15],
    "tired": [0.0, 0.0, 0.2, 0.0, 0.0, 0.8, 0.0, 0.2],
    "surprised": [0.15, 0.0, 0.0, 0.1, 0.0, 0.0, 1.0, 0.0],
    "calm": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    "gentle": [0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85],
    "serious": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9],
    "whisper": [0.0, 0.0, 0.0, 0.15, 0.0, 0.15, 0.0, 0.8],
}

EMOTION_INSTRUCTS = {
    "laugh": "Speak in a light, smiling, and relaxed tone",
    "happy": "Speak in a cheerful and happy tone",
    "excited": "Speak in an excited, energetic, and slightly faster tone",
    "gentle": "Speak in a gentle, soft, and warm tone",
    "whisper": "Speak in a lowered, quiet whispering tone",
    "perfunctory": "Speak in a casual, lazy, slightly drawn-out tone",
    "impatient": "Speak in an impatient and slightly irritable tone",
    "angry": "Speak in an angry and firm tone",
    "furious": "Speak in a furious, intense, and explosive tone",
    "serious": "Speak in a serious, steady, and articulate tone",
    "surprised": "Speak in a surprised tone with a sudden rise in pitch",
    "sigh": "Speak with a soft sigh and a slightly tired tone",
    "sad": "Speak in a sad, low, slightly choked-up tone",
    "sorrow": "Speak in a sorrowful and heavy tone",
    "aggrieved": "Speak in an aggrieved tone on the verge of tears",
    "melancholic": "Speak in a melancholic and low-energy tone",
    "afraid": "Speak in a frightened, trembling, tense voice",
    "nervous": "Speak in a nervous tone with slightly hurried, unsteady breath",
    "calm": "Speak in a calm, natural, and relaxed tone",
}

DEFAULT_MODEL_DIRS = {
    "indextts2": "models/IndexTTS-2",
    "cosyvoice2": "models/CosyVoice2-0.5B",
    "0.6B": "models/Qwen3-TTS-12Hz-0.6B-Base",
    "1.7B": "models/Qwen3-TTS-12Hz-1.7B-Base",
    "1.7B-custom": "models/Qwen3-TTS-12Hz-1.7B-CustomVoice",
}

_CACHE = {"engine": None, "model": None, "path": None, "prompt": {}}


def _resolve_path(p):
    path = Path(p)
    if path.is_absolute() or path.exists():
        return path
    candidate = BASE_DIR / path
    return candidate if candidate.exists() else path


def build_instruct(emotion, intensity=0.6, custom_instruct=""):
    """Build an instruct string from preset emotion tags or free-form description."""
    if custom_instruct and str(custom_instruct).strip():
        return str(custom_instruct).strip()
    if not emotion or not str(emotion).strip():
        return None

    raw = str(emotion).strip()
    words = [x.strip().lower() for x in re.split(r"[,，、/|\s]+", raw) if x.strip()]
    hits = []
    unmatched = []
    for w in words:
        if w in EMOTION_INSTRUCTS:
            if w not in hits:
                hits.append(w)
        else:
            unmatched.append(w)

    if hits:
        parts = [EMOTION_INSTRUCTS[h] for h in hits[:2]]
        if unmatched:
            parts.append("with a hint of " + ", ".join(unmatched))
        line = "; ".join(parts)
    else:
        line = raw if ("tone" in raw.lower() or "voice" in raw.lower()) else f"Speak in a {raw} tone"

    try:
        iv = float(intensity)
    except Exception:
        iv = 0.6
    iv = min(1.2, max(0.0, iv))
    if iv >= 0.85:
        line = f"{line}, with strong and expressive emotion"
    elif iv <= 0.35:
        line = f"{line}, with restrained and subtle emotion"
    return line


def emotion_to_vector(emotion):
    """Map emotion tags to IndexTTS2's 8-dim emotion vector; returns None if unmatched."""
    if not emotion or not str(emotion).strip():
        return None
    words = [x.strip().lower() for x in re.split(r"[,，、/|\s]+", str(emotion)) if x.strip()]
    vec = [0.0] * 8
    matched = 0
    for w in words:
        for k, v in EMOTION_VECTORS.items():
            if w == k or k in w:
                vec = [max(a, float(b)) for a, b in zip(vec, v)]
                matched += 1
                break
    if matched == 0:
        return None
    return [round(float(x), 3) for x in vec]


def split_clauses(text, mode="clause", limit=60):
    """按句末标点切句并保留末尾标点以便后续计算自然停顿。"""
    if mode == "none":
        return [text.strip()] if text and text.strip() else []

    parts = re.split(r"(?<=[。！？!?；;…])|(?<=\n)", text)
    out, buf = [], ""
    for p in parts:
        if not p or not p.strip():
            continue
        buf += p
        if len(buf.strip()) >= 4:
            out.append(buf)
            buf = ""
    if buf:
        if out:
            out[-1] += buf
        else:
            out.append(buf)

    final = []
    for p in out:
        if len(p) <= limit:
            final.append(p.strip())
            continue
        for q in re.split(r"(?<=[，,、])", p):
            if q and q.strip():
                final.append(q.strip())
    return [x for x in final if x]


# 匹配 `[情绪]` 或 `[情绪:0.85]`，但排除 CosyVoice2 副语言标签 `[laughter]` 等
_INLINE_TAG_RE = re.compile(r"\[([^\]\[:]+?)(?::([0-9]+(?:\.[0-9]+)?))?\]")


def parse_script(text, default_emotion="", default_intensity=0.6, split="clause"):
    """解析带行内 `[情绪:强度]` 标签的台本，保留 CosyVoice2 拟声标签 `[laughter]` 等。"""
    if not text or not str(text).strip():
        return []

    raw = str(text)
    blocks = []
    cur_emotion = str(default_emotion or "").strip()
    cur_intensity = float(default_intensity)
    pos = 0

    for m in _INLINE_TAG_RE.finditer(raw):
        tag_name = m.group(1).strip()
        if tag_name.lower() in PARALINGUISTIC_TAGS:
            continue
        chunk = raw[pos:m.start()]
        if chunk.strip():
            blocks.append((chunk, cur_emotion, cur_intensity))
        cur_emotion = tag_name
        if m.group(2) is not None:
            cur_intensity = min(1.2, max(0.0, float(m.group(2))))
        pos = m.end()

    tail = raw[pos:]
    if tail.strip():
        blocks.append((tail, cur_emotion, cur_intensity))

    segments = []
    for chunk, emo, iv in blocks:
        for clause in split_clauses(chunk, mode=split):
            segments.append({
                "text": clause,
                "emotion": emo,
                "intensity": iv,
                "instruct": "",
                "emo_ref": "",
            })
    return segments


def load_voice_pack(pack_name):
    """加载 `<BASE>/voicepack/<name>/voice.json` 及可选多情绪参考音池。"""
    if not pack_name:
        return {}
    pack_dir = _resolve_path(Path("voicepack") / pack_name)
    cfg_path = pack_dir / "voice.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"找不到音色包配置: {cfg_path}")

    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    ref_raw = data.get("ref", "")
    ref_path = _resolve_path(ref_raw) if ref_raw else None
    if ref_path and not ref_path.exists():
        alt = pack_dir / Path(ref_raw).name
        if alt.exists():
            ref_path = alt

    emotions_pool = {}
    for emo_key, item in (data.get("emotions") or {}).items():
        if isinstance(item, dict) and item.get("ref"):
            ep = _resolve_path(item["ref"])
            if not ep.exists() and (pack_dir / Path(item["ref"]).name).exists():
                ep = pack_dir / Path(item["ref"]).name
            emotions_pool[emo_key] = {
                "ref": str(ep),
                "ref_text": item.get("ref_text", ""),
            }

    return {
        "ref": str(ref_path) if ref_path else "",
        "ref_text": data.get("ref_text", ""),
        "emotions": emotions_pool,
        "voice": data.get("voice", ""),
    }


def _strip_paralinguistic(text):
    """非 CosyVoice 引擎去掉 `[laughter]`/`[breath]`/`<strong>` 避免按字面读出。"""
    cleaned = text
    for tag in PARALINGUISTIC_TAGS:
        cleaned = re.sub(rf"\[{tag}\]", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</?strong>", "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _detect_engine(requested, model_dir_override=""):
    if requested != "auto":
        return requested

    candidates = [
        ("indextts2", "indextts", DEFAULT_MODEL_DIRS["indextts2"]),
        ("cosyvoice2", "cosyvoice", DEFAULT_MODEL_DIRS["cosyvoice2"]),
        ("qwen3", "qwen_tts", DEFAULT_MODEL_DIRS["1.7B"]),
    ]

    # CosyVoice 常通过源码仓库路径导入
    cosy_root = Path(os.environ.get("COSYVOICE_ROOT") or "/content/deps/CosyVoice")
    if cosy_root.exists() and str(cosy_root) not in sys.path:
        sys.path.insert(0, str(cosy_root))
        matcha = cosy_root / "third_party" / "Matcha-TTS"
        if matcha.exists() and str(matcha) not in sys.path:
            sys.path.insert(0, str(matcha))

    indextts_root = Path(os.environ.get("INDEXTTS_ROOT") or "/content/deps/index-tts")
    if indextts_root.exists() and str(indextts_root) not in sys.path:
        sys.path.insert(0, str(indextts_root))

    importable = []
    for eng, mod, default_dir in candidates:
        has_mod = importlib.util.find_spec(mod) is not None
        mdir = _resolve_path(model_dir_override or default_dir)
        if has_mod and mdir.exists():
            return eng
        if has_mod:
            importable.append(eng)

    if importable:
        return importable[0]
    raise RuntimeError(
        "未检测到可用的 TTS 引擎（indextts / cosyvoice / qwen_tts）。"
        "请先运行 python scripts/setup_colab.py --install-deps --download-models"
    )


def _gap_seconds_for(text, base_gap_ms):
    base = max(0.0, float(base_gap_ms) / 1000.0)
    tail = text.strip()[-1:] if text.strip() else ""
    if tail in "。！？!?…\n":
        return max(base, 0.18)
    if tail in "，,、；;":
        return min(base, 0.07) if base > 0 else 0.06
    return base


def _concat_with_pauses(chunks, texts, sr, base_gap_ms):
    import numpy as np

    joined = []
    for i, wav in enumerate(chunks):
        if i > 0:
            pause_sec = _gap_seconds_for(texts[i - 1], base_gap_ms)
            if pause_sec > 0:
                joined.append(np.zeros(int(sr * pause_sec), dtype=np.float32))
        joined.append(np.asarray(wav, dtype=np.float32).reshape(-1))
    return np.concatenate(joined) if joined else np.zeros(0, dtype=np.float32)


def _synth_indextts2(segments, *, ref_audio, emo_ref="", model_dir="", gap_ms=100):
    import soundfile as sf

    indextts_root = Path(os.environ.get("INDEXTTS_ROOT") or "/content/deps/index-tts")
    if indextts_root.exists() and str(indextts_root) not in sys.path:
        sys.path.insert(0, str(indextts_root))

    from indextts.infer_v2 import IndexTTS2

    mdir = _resolve_path(model_dir or DEFAULT_MODEL_DIRS["indextts2"])
    cfg_path = mdir / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"IndexTTS2 配置文件不存在: {cfg_path}")
    if not ref_audio:
        raise ValueError("IndexTTS2 需要 --ref 或 --voice-pack 提供音色参考音频")

    if _CACHE["engine"] != "indextts2" or _CACHE["path"] != str(mdir):
        print(f"[tts:indextts2] 加载模型 {mdir}", flush=True)
        _CACHE["model"] = IndexTTS2(cfg_path=str(cfg_path), model_dir=str(mdir))
        _CACHE["engine"] = "indextts2"
        _CACHE["path"] = str(mdir)
    tts = _CACHE["model"]

    chunks, used_texts, sr = [], [], 24000
    with tempfile.TemporaryDirectory() as tmpd:
        for i, seg in enumerate(segments):
            clean_text = _strip_paralinguistic(seg["text"])
            if not clean_text:
                continue
            tmp_wav = Path(tmpd) / f"seg_{i}.wav"
            emo = seg.get("emotion", "")
            iv = min(1.2, max(0.0, float(seg.get("intensity", 0.8))))
            seg_emo_ref = seg.get("emo_ref") or emo_ref
            seg_instruct = seg.get("instruct", "")

            kw = {
                "spk_audio_prompt": str(ref_audio),
                "text": clean_text,
                "output_path": str(tmp_wav),
                "verbose": False,
            }
            if seg_emo_ref:
                kw["emo_audio_prompt"] = str(_resolve_path(seg_emo_ref))
                kw["emo_alpha"] = iv
            elif seg_instruct:
                kw["use_emo_text"] = True
                kw["emo_text"] = seg_instruct
                kw["emo_alpha"] = iv
            elif emo:
                vec = emotion_to_vector(emo)
                if vec is not None:
                    kw["emo_vector"] = vec
                    kw["emo_alpha"] = iv
                else:
                    kw["use_emo_text"] = True
                    kw["emo_text"] = emo
                    kw["emo_alpha"] = iv

            tts.infer(**kw)
            wav, seg_sr = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            sr = int(seg_sr)
            chunks.append(wav)
            used_texts.append(clean_text)
            print(f"[tts:indextts2] {i + 1}/{len(segments)} 段完成 ({emo or '默认'})", flush=True)

    return _concat_with_pauses(chunks, used_texts, sr, gap_ms), sr, len(chunks)


def _synth_cosyvoice2(segments, *, ref_audio, ref_text="", model_dir="", gap_ms=100):
    import numpy as np

    cosy_root = Path(os.environ.get("COSYVOICE_ROOT") or "/content/deps/CosyVoice")
    if cosy_root.exists() and str(cosy_root) not in sys.path:
        sys.path.insert(0, str(cosy_root))
        matcha = cosy_root / "third_party" / "Matcha-TTS"
        if matcha.exists() and str(matcha) not in sys.path:
            sys.path.insert(0, str(matcha))

    from cosyvoice.cli.cosyvoice import AutoModel

    mdir = _resolve_path(model_dir or DEFAULT_MODEL_DIRS["cosyvoice2"])
    if not mdir.exists():
        raise FileNotFoundError(f"CosyVoice2 模型目录不存在: {mdir}")
    if not ref_audio:
        raise ValueError("CosyVoice2 需要 --ref 或 --voice-pack 提供音色参考音频")

    if _CACHE["engine"] != "cosyvoice2" or _CACHE["path"] != str(mdir):
        print(f"[tts:cosyvoice2] 加载模型 {mdir}", flush=True)
        _CACHE["model"] = AutoModel(model_dir=str(mdir))
        _CACHE["engine"] = "cosyvoice2"
        _CACHE["path"] = str(mdir)
    cosy = _CACHE["model"]

    try:
        from cosyvoice.utils.file_utils import load_wav
        prompt_speech = load_wav(str(ref_audio), 16000)
    except Exception:
        prompt_speech = str(ref_audio)

    sr = int(getattr(cosy, "sample_rate", 22050))
    chunks, used_texts = [], []

    for i, seg in enumerate(segments):
        seg_text = seg["text"].strip()
        if not seg_text:
            continue
        emo = seg.get("emotion", "")
        iv = float(seg.get("intensity", 0.6))
        inst = build_instruct(emo, iv, seg.get("instruct", ""))

        seg_parts = []
        if inst:
            if not inst.endswith("<|endofprompt|>"):
                inst = f"{inst}<|endofprompt|>"
            gen = cosy.inference_instruct2(seg_text, inst, prompt_speech, stream=False)
        else:
            gen = cosy.inference_zero_shot(seg_text, str(ref_text or ""), prompt_speech, stream=False)

        for item in gen:
            tensor = item["tts_speech"]
            arr = tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)
            seg_parts.append(arr.reshape(-1).astype(np.float32))

        if seg_parts:
            chunks.append(np.concatenate(seg_parts))
            used_texts.append(seg_text)
        print(f"[tts:cosyvoice2] {i + 1}/{len(segments)} 段完成 ({emo or '自然'})", flush=True)

    return _concat_with_pauses(chunks, used_texts, sr, gap_ms), sr, len(chunks)


def _synth_qwen3(segments, *, ref_audio, ref_text="", voice="", qwen_variant="1.7B",
                 model_dir="", lang="Chinese", emotions_pool=None, gap_ms=100):
    import numpy as np
    import torch
    from qwen_tts import Qwen3TTSModel

    mdir = _resolve_path(model_dir or DEFAULT_MODEL_DIRS[qwen_variant])
    if not mdir.exists():
        raise FileNotFoundError(f"Qwen3-TTS 模型不存在: {mdir}")

    if _CACHE["engine"] != "qwen3" or _CACHE["path"] != str(mdir):
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device.startswith("cuda") else torch.bfloat16
        print(f"[tts:qwen3] 加载 {mdir} → {device} {dtype}", flush=True)
        _CACHE["model"] = Qwen3TTSModel.from_pretrained(
            str(mdir),
            device_map=device,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        _CACHE["engine"] = "qwen3"
        _CACHE["path"] = str(mdir)
        _CACHE["prompt"] = {}

    model = _CACHE["model"]
    clone_sig = inspect.signature(model.generate_voice_clone)
    supports_clone_instruct = "instruct" in clone_sig.parameters
    instruct_warned = False

    chunks, used_texts, sr = [], [], 24000
    emotions_pool = emotions_pool or {}

    for i, seg in enumerate(segments):
        clean_text = _strip_paralinguistic(seg["text"])
        if not clean_text:
            continue
        emo = seg.get("emotion", "")
        iv = float(seg.get("intensity", 0.6))
        inst = build_instruct(emo, iv, seg.get("instruct", ""))

        # 若音色包配了多情绪参考池，优先按当前情绪切换对应的真实参考音频
        seg_ref = ref_audio
        seg_ref_text = ref_text
        if emo and emo in emotions_pool:
            seg_ref = emotions_pool[emo]["ref"]
            seg_ref_text = emotions_pool[emo].get("ref_text") or ref_text

        kw = {
            "text": clean_text,
            "language": lang,
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 30,
            "repetition_penalty": 1.1,
        }

        if voice:
            kw["speaker"] = voice
            if inst:
                kw["instruct"] = inst
            out, sr = model.generate_custom_voice(**kw)
        else:
            if not seg_ref:
                raise ValueError("Qwen3-TTS 声音克隆需要 --ref 或 --voice-pack")
            key = (str(seg_ref), str(seg_ref_text or ""))
            if key not in _CACHE["prompt"]:
                fn = getattr(model, "create_voice_clone_prompt", None)
                if fn is not None:
                    try:
                        _CACHE["prompt"][key] = fn(
                            ref_audio=str(seg_ref),
                            ref_text=str(seg_ref_text or ""),
                            x_vector_only_mode=False,
                        )
                    except Exception as e:
                        print(f"[tts:qwen3] 音色特征提取失败（回退直接传参）：{e}", flush=True)
                        _CACHE["prompt"][key] = None
                else:
                    _CACHE["prompt"][key] = None
            cached_prompt = _CACHE["prompt"].get(key)
            if cached_prompt is not None:
                kw["voice_clone_prompt"] = cached_prompt
            else:
                kw["ref_audio"] = str(seg_ref)
                kw["ref_text"] = str(seg_ref_text or "")

            if inst:
                if supports_clone_instruct:
                    kw["instruct"] = inst
                elif not instruct_warned:
                    print(
                        "[tts:qwen3] 提示：当前 Base 模型 generate_voice_clone 不支持 instruct，"
                        "建议配多情绪 voicepack 或改用 --engine indextts2/cosyvoice2。",
                        flush=True,
                    )
                    instruct_warned = True

            out, sr = model.generate_voice_clone(**kw)

        seg_wavs = [np.asarray(w, dtype=np.float32).reshape(-1) for w in out]
        if seg_wavs:
            chunks.append(np.concatenate(seg_wavs))
            used_texts.append(clean_text)
        print(f"[tts:qwen3] {i + 1}/{len(segments)} 段完成 ({emo or '默认'})", flush=True)

    return _concat_with_pauses(chunks, used_texts, int(sr), gap_ms), int(sr), len(chunks)


def _write_audio(wav, sr, out_path):
    import soundfile as sf

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".mp3":
        ff = shutil.which("ffmpeg")
        if not ff:
            raise RuntimeError("输出 .mp3 需要 ffmpeg，但当前环境未找到 ffmpeg")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = Path(tf.name)
        try:
            sf.write(str(tmp_wav), wav, sr, subtype="PCM_16")
            subprocess.run(
                [ff, "-y", "-i", str(tmp_wav), "-b:a", "192k", str(out_path)],
                check=True,
                capture_output=True,
            )
        finally:
            tmp_wav.unlink(missing_ok=True)
    else:
        sf.write(str(out_path), wav, sr, subtype="PCM_16")


def main():
    ap = argparse.ArgumentParser(description="多引擎真实情绪 TTS（IndexTTS2 / CosyVoice2 / Qwen3-TTS）")
    ap.add_argument("--text", default="", help="待合成文本，支持 [温柔]...[开心:0.85]... 行内情绪标签")
    ap.add_argument("--text-file", default="", help="从文本文件读取台本")
    ap.add_argument("--script-json", default="", help="JSON 台本数组 [{text, emotion?, intensity?, instruct?, emo_ref?}]")
    ap.add_argument("--out", required=True, help="输出音频路径（.wav 或 .mp3）")
    ap.add_argument("--engine", default="auto", choices=["auto", "indextts2", "cosyvoice2", "qwen3"],
                    help="TTS 引擎，默认 auto 按 indextts2 -> cosyvoice2 -> qwen3 探测")
    ap.add_argument("--model", default="1.7B", choices=["0.6B", "1.7B", "1.7B-custom"],
                    help="Qwen3-TTS 模型规格")
    ap.add_argument("--model-dir", default="", help="Override default model directory")
    ap.add_argument("--voice-pack", default="", help="Voice pack name (reads voicepack/<name>/voice.json)")
    ap.add_argument("--ref", default="", help="Reference audio wav path")
    ap.add_argument("--ref-text", default="", help="Transcript of reference audio")
    ap.add_argument("--voice", default="", help="Built-in Qwen3 CustomVoice speaker name")
    ap.add_argument("--emotion", default="", help="Default emotion (preset tag or free-form description)")
    ap.add_argument("--intensity", type=float, default=0.6, help="Emotion intensity (0.0 ~ 1.2)")
    ap.add_argument("--instruct", default="", help="Free-form emotion instruction text")
    ap.add_argument("--emo-ref", default="", help="IndexTTS2 emotion reference audio path")
    ap.add_argument("--lang", default="Chinese")
    ap.add_argument("--split", default="clause", choices=["clause", "none"])
    ap.add_argument("--gap-ms", type=int, default=100, help="Base pause between clauses in ms")
    a = ap.parse_args()

    pack = load_voice_pack(a.voice_pack) if a.voice_pack else {}
    ref_audio = str(_resolve_path(a.ref)) if a.ref else pack.get("ref", "")
    ref_text = a.ref_text or pack.get("ref_text", "")
    voice = a.voice or pack.get("voice", "")
    emotions_pool = pack.get("emotions", {})

    if a.script_json:
        raw_items = json.loads(Path(a.script_json).read_text(encoding="utf-8"))
        segments = []
        for item in raw_items:
            t = str(item.get("text", "")).strip()
            if not t:
                continue
            emo = item.get("emotion", a.emotion)
            iv = float(item.get("intensity", a.intensity))
            inst = item.get("instruct", a.instruct)
            eref = item.get("emo_ref", a.emo_ref)
            for cl in split_clauses(t, mode=a.split):
                segments.append({
                    "text": cl,
                    "emotion": emo,
                    "intensity": iv,
                    "instruct": inst,
                    "emo_ref": eref,
                })
    else:
        raw_text = a.text
        if not raw_text and a.text_file:
            raw_text = Path(a.text_file).read_text(encoding="utf-8")
        if not raw_text or not raw_text.strip():
            print(json.dumps({"ok": False, "error": "Provide --text, --text-file, or --script-json"}, ensure_ascii=False))
            sys.exit(2)
        segments = parse_script(raw_text, default_emotion=a.emotion, default_intensity=a.intensity, split=a.split)
        for seg in segments:
            if a.instruct:
                seg["instruct"] = a.instruct
            if a.emo_ref:
                seg["emo_ref"] = a.emo_ref

    if not segments:
        print(json.dumps({"ok": False, "error": "No synthesizable segments found"}, ensure_ascii=False))
        sys.exit(1)

    engine = _detect_engine(a.engine, a.model_dir)
    if engine == "indextts2":
        wav, sr, n = _synth_indextts2(
            segments, ref_audio=ref_audio, emo_ref=a.emo_ref,
            model_dir=a.model_dir, gap_ms=a.gap_ms,
        )
    elif engine == "cosyvoice2":
        wav, sr, n = _synth_cosyvoice2(
            segments, ref_audio=ref_audio, ref_text=ref_text,
            model_dir=a.model_dir, gap_ms=a.gap_ms,
        )
    else:
        wav, sr, n = _synth_qwen3(
            segments, ref_audio=ref_audio, ref_text=ref_text, voice=voice,
            qwen_variant=a.model, model_dir=a.model_dir, lang=a.lang,
            emotions_pool=emotions_pool, gap_ms=a.gap_ms,
        )

    if wav.size == 0:
        print(json.dumps({"ok": False, "error": "合成输出为空"}, ensure_ascii=False))
        sys.exit(1)

    _write_audio(wav, sr, a.out)
    dur = wav.size / float(sr)
    print(json.dumps({
        "ok": True,
        "engine": engine,
        "out": str(a.out),
        "seconds": round(dur, 2),
        "sampleRate": sr,
        "segments": n,
        "emotion": a.emotion or None,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
