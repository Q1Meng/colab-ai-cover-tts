# -*- coding: utf-8 -*-
"""Colab 翻唱 + 情绪语音合成流水线 —— 总入口

支持：
  1. AI 翻唱（S1~S6）：支持本地音频或云端 URL（直链 / yt-dlp），支持手动 --start/--duration 或自动 --chorus
  2. 多引擎真实情绪 TTS（--tts-text / --tts-text-file / --tts-script-json）
  3. 3M 带宽优化：--out-mp3 可同步输出 320k MP3，便于回传服务器

用法：
    # 翻唱（云端拉取 URL，避免占服务器 3M 上行）
    python pipeline.py --song "https://..." --model dafeiyu.pth --out work --chorus --out-mp3
    # 语音合成
    python pipeline.py --tts-text "[温柔]你好[开心:0.85]出发吧" --tts-voice-pack nene --out work
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

BASE = Path(os.environ.get("COVER_BASE") or Path(__file__).resolve().parent)
LIB = BASE / "lib"
RVC_ROOT = Path(os.environ.get("RVC_ROOT") or (BASE / "rvc"))
MODELS = BASE / "models"
PY = sys.executable


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, tag, cwd=None, timeout=3600):
    log(f">> {tag}")
    t0 = time.time()
    p = subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    dt = time.time() - t0
    if p.returncode != 0:
        tail = (p.stdout or "")[-1200:] + "\n" + (p.stderr or "")[-1800:]
        raise RuntimeError(f"{tag} 失败 (exit {p.returncode}, {dt:.0f}s)\n{tail}")
    log(f"OK {tag} ({dt:.0f}s)")
    return p


def _looks_like_text_or_html(path):
    try:
        head = Path(path).read_bytes()[:256].lstrip().lower()
        return head.startswith((b"<!doctype", b"<html", b"{"))
    except Exception:
        return False


def 下载源曲(url, out_dir):
    """直接在 Colab 云端拉取输入音频 URL（优先直链 curl，网页链接回退 yt-dlp）。"""
    dl_dir = out_dir / "downloaded_audio"
    dl_dir.mkdir(parents=True, exist_ok=True)
    raw_file = dl_dir / "source_raw"

    yt_dlp = shutil.which("yt-dlp")
    is_direct_audio = any(url.lower().split("?")[0].endswith(ext) for ext in (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"))

    if is_direct_audio or not yt_dlp:
        p = subprocess.run(["curl", "-fSL", "--max-time", "300", "-o", str(raw_file), url], capture_output=True, text=True)
        if p.returncode == 0 and raw_file.exists() and raw_file.stat().st_size > 1024 and not _looks_like_text_or_html(raw_file):
            log(f"云端直链下载成功: {raw_file.stat().st_size // 1024} KB")
            return raw_file

    if not yt_dlp:
        raise RuntimeError(f"无法直接下载音频且未安装 yt-dlp: {url}")

    tpl = str(dl_dir / "source.%(ext)s")
    run([yt_dlp, "-f", "bestaudio/best", "-x", "--audio-format", "wav", "-o", tpl, url], "云端 yt-dlp 拉取音频")
    candidates = sorted(dl_dir.glob("source.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise RuntimeError(f"yt-dlp 未产出音频文件: {url}")
    return candidates[0]


def 分离(song, out_dir, *, two_stage=True):
    """S1 人声/伴奏（mel_band_roformer）+ S2 主唱/和声（bs_roformer）。"""
    sep_in = out_dir / "sep_in"
    sep_in.mkdir(parents=True, exist_ok=True)
    for f in sep_in.iterdir():
        if f.is_file():
            f.unlink()
    shutil.copy2(song, sep_in / "mix.wav")

    msst = BASE / "msst"
    inf = msst / "inference.py"
    if not inf.exists():
        raise RuntimeError(f"MSST 不存在: {inf}")

    # S1: 人声 / 伴奏
    run([
        PY, str(inf),
        "--model_type", "mel_band_roformer",
        "--config_path", str(msst / "configs" / "config_vocals_mel_band_roformer_kim.yaml"),
        "--start_check_point", str(MODELS / "MelBandRoformer_kim.ckpt"),
        "--input_folder", str(sep_in),
        "--store_dir", str(out_dir / "sep"),
        "--extract_instrumental",
        "--disable_detailed_pbar",
    ], "S1 人声分离", cwd=msst)

    vocals = out_dir / "sep" / "mix" / "vocals.wav"
    inst = out_dir / "sep" / "mix" / "instrumental.wav"
    if not vocals.exists():
        raise RuntimeError(f"S1 没产出 vocals: {vocals}")
    log(f"S1 产出 vocals={vocals.stat().st_size // 1024}KB inst={inst.stat().st_size // 1024 if inst.exists() else 0}KB")

    if not two_stage:
        return vocals, (inst if inst.exists() else None), None

    # S2: 主唱 / 和声（bs_roformer + --extract_instrumental）
    kara_in = out_dir / "kara_in"
    kara_in.mkdir(parents=True, exist_ok=True)
    for f in kara_in.iterdir():
        if f.is_file():
            f.unlink()
    shutil.copy2(vocals, kara_in / "vocals.wav")

    run([
        PY, str(inf),
        "--model_type", "bs_roformer",
        "--config_path", str(msst / "configs" / "config_karaoke_frazer_becruily.yaml"),
        "--start_check_point", str(MODELS / "bs_roformer_karaoke_frazer_becruily.ckpt"),
        "--input_folder", str(kara_in),
        "--store_dir", str(out_dir / "kara"),
        "--extract_instrumental",
        "--disable_detailed_pbar",
    ], "S2 主副歌分离", cwd=msst)

    kara_dir = out_dir / "kara" / "vocals"
    lead = kara_dir / "vocals.wav"
    harm = kara_dir / "instrumental.wav"
    if not lead.exists():
        log("S2 没产出 vocals，退回用 S1 的人声当主唱")
        return vocals, (inst if inst.exists() else None), None

    log(f"S2 产出 lead={lead.stat().st_size // 1024}KB harm={harm.stat().st_size // 1024 if harm.exists() else 0}KB")
    return lead, (inst if inst.exists() else None), (harm if harm.exists() else None)


def 换声(src, model, out, *, index="", pitch=0, f0="rmvpe", index_rate=0.75,
       protect=0.33, fp32=False, backend="auto"):
    cmd = [
        PY, str(LIB / "rvc_infer.py"),
        "--model", str(model), "--src", str(src), "--out", str(out),
        "--pitch", str(int(pitch)), "--f0", str(f0),
        "--index-rate", str(index_rate), "--protect", str(protect),
        "--backend", str(backend),
    ]
    if index:
        cmd += ["--index", str(index)]
    if fp32:
        cmd += ["--fp32"]
    run(cmd, "S4 换声", cwd=BASE)
    if not Path(out).exists():
        raise RuntimeError(f"换声没产出: {out}")
    return out


def 移调(src, out, key):
    """S3 整曲移调。"""
    if abs(key) < 1e-6:
        shutil.copy2(src, out)
        return out
    from pedalboard import Pedalboard, PitchShift
    import soundfile as sf

    y, sr = sf.read(str(src), always_2d=False)
    board = Pedalboard([PitchShift(semitones=float(key))])
    y2 = board(y, sr)
    sf.write(str(out), y2, sr, subtype="PCM_16")
    return out


def 造静音轨(refwav, out):
    """mix.py 硬性要求三轨齐全且严格对齐（30ms 内、同采样率）。"""
    import soundfile as sf

    info = sf.info(str(refwav))
    import numpy as np

    y = np.zeros((info.frames, info.channels), dtype=np.float32)
    if info.channels == 1:
        y = y.reshape(-1)
    sf.write(str(out), y, info.samplerate, subtype="PCM_16")
    return out


def 混音(inst, lead, harm, out, *, profile="standard", target_lufs=-14.0, vocals_only=False):
    """S5 混音母带 + S6 验收。"""
    if vocals_only or not inst:
        script = LIB / "vocals_only.py"
        if not script.exists():
            raise RuntimeError(f"缺 vocals_only.py: {script}")
        run([PY, str(script), "--in", str(lead), "--out", str(out),
             "--target-lufs", str(target_lufs)], "S5 清唱母带")
    else:
        script = LIB / "mix.py"
        if not script.exists():
            raise RuntimeError(f"缺 mix.py: {script}")
        harm轨 = harm
        if not harm轨:
            harm轨 = out.parent / f"{Path(out).stem}.harm_silent.wav"
            造静音轨(lead, harm轨)
        args = [
            PY, str(script), "--mix-dir", str(LIB), "--out", str(out),
            "--profile", profile, "--target", str(target_lufs),
            "--set", f"inst={inst}", "--set", f"lead={lead}", "--set", f"harm={harm轨}",
        ]
        run(args, "S5 混音母带")

    vjson = Path(str(out)).with_suffix(".verify.json")
    vscript = LIB / "verify_mix.py"
    if vscript.exists():
        run([PY, str(vscript), str(out), "--json", str(vjson),
             "--target-lufs", str(target_lufs)], "S6 验收")
    verdict = {}
    if vjson.exists():
        try:
            verdict = json.loads(vjson.read_text(encoding="utf-8"))
        except Exception:
            pass
    return verdict


def tts阶段(out, *, text="", text_file="", script_json="", engine="auto",
          voice_pack="", ref="", ref_text="", voice="", emotion="",
          intensity=0.6, instruct="", emo_ref="", model="1.7B",
          model_dir="", split="clause"):
    cmd = [
        PY, str(LIB / "tts_synth.py"),
        "--out", str(out),
        "--engine", str(engine),
        "--model", str(model),
        "--split", str(split),
    ]
    if text:
        cmd += ["--text", text]
    if text_file:
        cmd += ["--text-file", str(text_file)]
    if script_json:
        cmd += ["--script-json", str(script_json)]
    if voice_pack:
        cmd += ["--voice-pack", str(voice_pack)]
    if ref:
        cmd += ["--ref", str(ref)]
    if ref_text:
        cmd += ["--ref-text", ref_text]
    if voice:
        cmd += ["--voice", voice]
    if emotion:
        cmd += ["--emotion", emotion, "--intensity", str(intensity)]
    if instruct:
        cmd += ["--instruct", instruct]
    if emo_ref:
        cmd += ["--emo-ref", str(emo_ref)]
    if model_dir:
        cmd += ["--model-dir", str(model_dir)]

    p = run(cmd, "TTS 合成", cwd=BASE)
    for line in (p.stdout or "").splitlines()[::-1]:
        t = line.strip()
        if t.startswith("{"):
            try:
                return json.loads(t)
            except Exception:
                pass
    return {"ok": Path(out).exists(), "out": str(out)}


def 副歌定位(song, seconds=60.0):
    """自动找副歌段。"""
    try:
        import librosa
        import numpy as np

        y, sr = librosa.load(str(song), sr=22050, mono=True)
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        vocal_band = (freqs >= 200) & (freqs <= 4000)
        e = S[vocal_band].mean(axis=0)
        win = max(1, int(sr / 512 * 2))
        e = np.convolve(e, np.ones(win) / win, mode="same")
        seg = int(seconds * sr / 512)
        if seg >= len(e):
            return 0.0, float(len(y) / sr)
        best, best_i = -1, 0
        for i in range(0, len(e) - seg, max(1, seg // 10)):
            score = float(e[i:i + seg].mean())
            if score > best:
                best, best_i = score, i
        start = best_i * 512 / sr
        return float(start), float(min(seconds, len(y) / sr))
    except Exception as e:
        log(f"副歌定位失败（用整首）：{e}")
        return 0.0, 0.0


def main():
    ap = argparse.ArgumentParser(description="Colab AI 翻唱 + 多引擎真实情绪语音合成总入口")
    ap.add_argument("--song", default="", help="输入音频路径或云端下载 URL")
    ap.add_argument("--model", default="dafeiyu.pth", help="RVC 音色 .pth")
    ap.add_argument("--index", default="", help=".index（可选）")
    ap.add_argument("--out", required=True, help="工作输出目录")
    ap.add_argument("--key", type=float, default=0, help="整曲移调半音")
    ap.add_argument("--pitch", type=int, default=0, help="换声升调（默认跟随 --key）")
    ap.add_argument("--chorus", action="store_true", help="自动定位并只唱副歌")
    ap.add_argument("--chorus-seconds", type=float, default=60.0)
    ap.add_argument("--start", type=float, default=-1.0, help="手动截取起始秒数（>=0 时生效）")
    ap.add_argument("--duration", type=float, default=0.0, help="手动截取时长秒数（>0 时生效）")
    ap.add_argument("--vocals-only", action="store_true", help="纯清唱")
    ap.add_argument("--no-karaoke", action="store_true", help="跳过 S2 主副歌分离")
    ap.add_argument("--profile", default="standard")
    ap.add_argument("--target-lufs", type=float, default=-14.0)
    ap.add_argument("--fp32", action="store_true", help="换声用 fp32")
    ap.add_argument("--rvc-backend", default="auto", choices=["auto", "native", "rvc-python"])
    ap.add_argument("--out-mp3", action="store_true", help="同步导出 320k master.mp3，方便回传 3M 服务器")
    # TTS 分支
    ap.add_argument("--tts-text", default="", help="TTS 合成台词")
    ap.add_argument("--tts-text-file", default="", help="TTS 文本台本文件")
    ap.add_argument("--tts-script-json", default="", help="TTS 结构化 JSON 台本")
    ap.add_argument("--tts-engine", default="auto", choices=["auto", "indextts2", "cosyvoice2", "qwen3"])
    ap.add_argument("--tts-model", default="1.7B", choices=["0.6B", "1.7B", "1.7B-custom"])
    ap.add_argument("--tts-model-dir", default="")
    ap.add_argument("--tts-voice-pack", default="")
    ap.add_argument("--tts-ref", default="")
    ap.add_argument("--tts-ref-text", default="")
    ap.add_argument("--tts-voice", default="")
    ap.add_argument("--emotion", default="")
    ap.add_argument("--intensity", type=float, default=0.6)
    ap.add_argument("--tts-instruct", default="")
    ap.add_argument("--tts-emo-ref", default="")
    a = ap.parse_args()

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # ── TTS 分支 ──
    if a.tts_text or a.tts_text_file or a.tts_script_json:
        log(f"TTS 模式：engine={a.tts_engine}")
        out_audio = out / ("tts.mp3" if a.out_mp3 else "tts.wav")
        r = tts阶段(
            out_audio,
            text=a.tts_text,
            text_file=a.tts_text_file,
            script_json=a.tts_script_json,
            engine=a.tts_engine,
            voice_pack=a.tts_voice_pack,
            ref=a.tts_ref,
            ref_text=a.tts_ref_text,
            voice=a.tts_voice,
            emotion=a.emotion,
            intensity=a.intensity,
            instruct=a.tts_instruct,
            emo_ref=a.tts_emo_ref,
            model=a.tts_model,
            model_dir=a.tts_model_dir,
            split="clause",
        )
        print(json.dumps({"ok": bool(r.get("ok")), "mode": "tts", **r}, ensure_ascii=False))
        return

    # ── 翻唱分支 ──
    if not a.song:
        print(json.dumps({"ok": False, "error": "请提供 --song 或 --tts-text"}, ensure_ascii=False))
        sys.exit(2)

    if a.song.startswith(("http://", "https://")):
        song = 下载源曲(a.song, out)
    else:
        song = Path(a.song)
        if not song.exists():
            print(json.dumps({"ok": False, "error": f"找不到输入: {song}"}, ensure_ascii=False))
            sys.exit(2)

    ff = shutil.which("ffmpeg") or str(BASE / "ffmpeg")
    工作源 = out / "src.wav"
    if a.start >= 0 or a.duration > 0:
        cmd = [ff, "-y"]
        if a.start >= 0:
            cmd += ["-ss", str(a.start)]
        cmd += ["-i", str(song)]
        if a.duration > 0:
            cmd += ["-t", str(a.duration)]
        cmd += ["-ar", "44100", "-ac", "2", str(工作源)]
        run(cmd, "手动截取片段")
    elif a.chorus:
        start, dur = 副歌定位(song, a.chorus_seconds)
        log(f"副歌段：{start:.1f}s 起，长 {dur:.1f}s")
        run([
            ff, "-y", "-ss", str(start), "-i", str(song),
            "-t", str(min(dur, a.chorus_seconds)),
            "-ar", "44100", "-ac", "2", str(工作源),
        ], "截取副歌")
    else:
        run([ff, "-y", "-i", str(song), "-ar", "44100", "-ac", "2", str(工作源)], "转码")

    # S3 移调（整曲）
    if abs(a.key) > 1e-6:
        移调(工作源, out / "src_shift.wav", a.key)
        工作源 = out / "src_shift.wav"

    # S1/S2
    lead, inst, harm = 分离(工作源, out, two_stage=not a.no_karaoke and not a.vocals_only)
    if a.vocals_only:
        inst, harm = None, None

    # S4 换声
    model_path = MODELS / Path(a.model).name if (MODELS / Path(a.model).name).exists() else Path(a.model)
    lead_out = out / "lead_conv.wav"
    换声(
        lead,
        model_path,
        lead_out,
        index=a.index,
        pitch=a.pitch if a.pitch != 0 else int(round(a.key)),
        index_rate=0.75,
        protect=0.33,
        fp32=a.fp32,
        backend=a.rvc_backend,
    )

    # S5/S6
    master = out / "master.wav"
    verdict = 混音(
        inst,
        lead_out,
        harm,
        master,
        profile=a.profile,
        target_lufs=a.target_lufs,
        vocals_only=a.vocals_only,
    )

    master_mp3 = None
    if a.out_mp3 and master.exists():
        master_mp3 = out / "master.mp3"
        run([ff, "-y", "-i", str(master), "-b:a", "320k", str(master_mp3)], "导出 320k MP3")

    checks = verdict.get("checks") or []
    verify_ok = all(bool(c.get("pass")) for c in checks) if checks else verdict.get("ok")
    dur_sec = (verdict.get("target") or {}).get("seconds") or verdict.get("duration") or 0
    result = {
        "ok": master.exists(),
        "master": str(master),
        "masterMp3": str(master_mp3) if master_mp3 and master_mp3.exists() else None,
        "lead": str(lead_out),
        "inst": str(inst) if inst else None,
        "harm": str(harm) if harm else None,
        "verify": str(master.with_suffix(".verify.json")),
        "verifyOk": verify_ok,
        "durationSec": round(float(dur_sec), 2),
        "key": a.key,
        "model": str(model_path),
        "mode": "cover",
    }
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FAIL {e}")
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
        sys.exit(1)
