# -*- coding: utf-8 -*-
"""Main entry point for Colab AI Cover (S1-S6) and multi-engine emotional TTS.

Supports:
  1. AI Cover (S1-S6): local audio or cloud URL (direct / yt-dlp), manual --start/--duration or auto --chorus
  2. Multi-engine emotional TTS (--tts-text / --tts-text-file / --tts-script-json)
  3. Low-bandwidth export: --out-mp3 exports a 320k master.mp3 alongside master.wav

Usage:
    # AI cover (fetch URL directly in Colab)
    python pipeline.py --song "https://example.com/song.mp3" --model voice.pth --out work --chorus --out-mp3
    # Emotional TTS
    python pipeline.py --tts-text "[gentle]Hello[happy:0.85]Let's go" --tts-ref ref.wav --out work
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
        raise RuntimeError(f"{tag} failed (exit {p.returncode}, {dt:.0f}s)\n{tail}")
    log(f"OK {tag} ({dt:.0f}s)")
    return p


def _looks_like_text_or_html(path):
    try:
        head = Path(path).read_bytes()[:256].lstrip().lower()
        return head.startswith((b"<!doctype", b"<html", b"{"))
    except Exception:
        return False


def download_source_audio(url, out_dir):
    """Fetch source audio URL directly in Colab (direct curl first, yt-dlp fallback)."""
    dl_dir = out_dir / "downloaded_audio"
    dl_dir.mkdir(parents=True, exist_ok=True)
    raw_file = dl_dir / "source_raw"

    yt_dlp = shutil.which("yt-dlp")
    is_direct_audio = any(
        url.lower().split("?")[0].endswith(ext)
        for ext in (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac")
    )

    if is_direct_audio or not yt_dlp:
        p = subprocess.run(
            ["curl", "-fSL", "--max-time", "300", "-o", str(raw_file), url],
            capture_output=True,
            text=True,
        )
        if (
            p.returncode == 0
            and raw_file.exists()
            and raw_file.stat().st_size > 1024
            and not _looks_like_text_or_html(raw_file)
        ):
            log(f"Direct audio download OK: {raw_file.stat().st_size // 1024} KB")
            return raw_file

    if not yt_dlp:
        raise RuntimeError(f"Failed to download audio directly and yt-dlp is not installed: {url}")

    tpl = str(dl_dir / "source.%(ext)s")
    run([yt_dlp, "-f", "bestaudio/best", "-x", "--audio-format", "wav", "-o", tpl, url], "Download audio via yt-dlp")
    candidates = sorted(dl_dir.glob("source.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise RuntimeError(f"yt-dlp produced no audio file: {url}")
    return candidates[0]


def separate_tracks(song, out_dir, *, two_stage=True):
    """S1 vocals/instrumental (mel_band_roformer) + S2 lead/backing (bs_roformer)."""
    sep_in = out_dir / "sep_in"
    sep_in.mkdir(parents=True, exist_ok=True)
    for f in sep_in.iterdir():
        if f.is_file():
            f.unlink()
    shutil.copy2(song, sep_in / "mix.wav")

    msst = BASE / "msst"
    inf = msst / "inference.py"
    if not inf.exists():
        raise RuntimeError(f"MSST inference script not found: {inf}")

    # S1: vocals / instrumental
    run([
        PY, str(inf),
        "--model_type", "mel_band_roformer",
        "--config_path", str(msst / "configs" / "config_vocals_mel_band_roformer_kim.yaml"),
        "--start_check_point", str(MODELS / "MelBandRoformer_kim.ckpt"),
        "--input_folder", str(sep_in),
        "--store_dir", str(out_dir / "sep"),
        "--extract_instrumental",
        "--disable_detailed_pbar",
    ], "S1 vocal separation", cwd=msst)

    vocals = out_dir / "sep" / "mix" / "vocals.wav"
    inst = out_dir / "sep" / "mix" / "instrumental.wav"
    if not vocals.exists():
        raise RuntimeError(f"S1 did not produce vocals: {vocals}")
    log(f"S1 output vocals={vocals.stat().st_size // 1024}KB inst={inst.stat().st_size // 1024 if inst.exists() else 0}KB")

    if not two_stage:
        return vocals, (inst if inst.exists() else None), None

    # S2: lead / backing vocals (bs_roformer + --extract_instrumental)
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
    ], "S2 lead/backing separation", cwd=msst)

    kara_dir = out_dir / "kara" / "vocals"
    lead = kara_dir / "vocals.wav"
    harm = kara_dir / "instrumental.wav"
    if not lead.exists():
        log("S2 did not produce vocals.wav; falling back to S1 vocals as lead")
        return vocals, (inst if inst.exists() else None), None

    log(f"S2 output lead={lead.stat().st_size // 1024}KB harm={harm.stat().st_size // 1024 if harm.exists() else 0}KB")
    return lead, (inst if inst.exists() else None), (harm if harm.exists() else None)


def convert_voice(src, model, out, *, index="", pitch=0, f0="rmvpe", index_rate=0.75,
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
    run(cmd, "S4 voice conversion", cwd=BASE)
    if not Path(out).exists():
        raise RuntimeError(f"Voice conversion produced no output: {out}")
    return out


def shift_key(src, out, key):
    """S3 full-track key shift."""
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


def make_silent_track(refwav, out):
    """Create a silent track matching sample rate and duration for 3-track mix.py."""
    import numpy as np
    import soundfile as sf

    info = sf.info(str(refwav))
    y = np.zeros((info.frames, info.channels), dtype=np.float32)
    if info.channels == 1:
        y = y.reshape(-1)
    sf.write(str(out), y, info.samplerate, subtype="PCM_16")
    return out


def mix_and_master(inst, lead, harm, out, *, profile="standard", target_lufs=-14.0, vocals_only=False):
    """S5 mix/master + S6 technical verification."""
    if vocals_only or not inst:
        script = LIB / "vocals_only.py"
        if not script.exists():
            raise RuntimeError(f"Missing vocals_only.py: {script}")
        run([PY, str(script), "--src", str(lead), "--out", str(out),
             "--target", str(target_lufs)], "S5 vocals-only master")
    else:
        script = LIB / "mix.py"
        if not script.exists():
            raise RuntimeError(f"Missing mix.py: {script}")
        harm_track = harm
        if not harm_track:
            harm_track = out.parent / f"{Path(out).stem}.harm_silent.wav"
            make_silent_track(lead, harm_track)
        args = [
            PY, str(script), "--mix-dir", str(LIB), "--out", str(out),
            "--profile", profile, "--target", str(target_lufs),
            "--set", f"inst={inst}", "--set", f"lead={lead}", "--set", f"harm={harm_track}",
        ]
        run(args, "S5 mix & master")

    vjson = Path(str(out)).with_suffix(".verify.json")
    vscript = LIB / "verify_mix.py"
    if vscript.exists():
        run([PY, str(vscript), str(out), "--json", str(vjson),
             "--target-lufs", str(target_lufs)], "S6 verification")
    verdict = {}
    if vjson.exists():
        try:
            verdict = json.loads(vjson.read_text(encoding="utf-8"))
        except Exception:
            pass
    return verdict


def run_tts(out, *, text="", text_file="", script_json="", engine="auto",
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

    p = run(cmd, "TTS synthesis", cwd=BASE)
    for line in (p.stdout or "").splitlines()[::-1]:
        t = line.strip()
        if t.startswith("{"):
            try:
                return json.loads(t)
            except Exception:
                pass
    return {"ok": Path(out).exists(), "out": str(out)}


def detect_chorus(song, seconds=60.0):
    """Automatically locate the highest-energy vocal chorus segment."""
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
        log(f"Chorus detection failed (using full song): {e}")
        return 0.0, 0.0


def main():
    ap = argparse.ArgumentParser(description="Colab AI Cover + Multi-Engine Emotional TTS Pipeline")
    ap.add_argument("--song", default="", help="Input audio path or cloud URL")
    ap.add_argument("--model", default="voice.pth", help="RVC voice model .pth")
    ap.add_argument("--index", default="", help="Optional RVC .index file")
    ap.add_argument("--out", required=True, help="Output working directory")
    ap.add_argument("--key", type=float, default=0, help="Full-track key shift in semitones")
    ap.add_argument("--pitch", type=int, default=0, help="Voice conversion pitch shift (defaults to --key)")
    ap.add_argument("--chorus", action="store_true", help="Auto-detect and convert chorus segment only")
    ap.add_argument("--chorus-seconds", type=float, default=60.0)
    ap.add_argument("--start", type=float, default=-1.0, help="Manual clip start time in seconds (>=0)")
    ap.add_argument("--duration", type=float, default=0.0, help="Manual clip duration in seconds (>0)")
    ap.add_argument("--vocals-only", action="store_true", help="Pure vocals-only mode")
    ap.add_argument("--no-karaoke", action="store_true", help="Skip S2 lead/backing vocal split")
    ap.add_argument("--profile", default="standard")
    ap.add_argument("--target-lufs", type=float, default=-14.0)
    ap.add_argument("--fp32", action="store_true", help="Use fp32 for RVC inference")
    ap.add_argument("--rvc-backend", default="auto", choices=["auto", "native", "rvc-python"])
    ap.add_argument("--out-mp3", action="store_true", help="Export 320k master.mp3 alongside master.wav")
    # TTS arguments
    ap.add_argument("--tts-text", default="", help="TTS text script")
    ap.add_argument("--tts-text-file", default="", help="TTS text file path")
    ap.add_argument("--tts-script-json", default="", help="TTS structured JSON script path")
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

    # ── TTS branch ──
    if a.tts_text or a.tts_text_file or a.tts_script_json:
        log(f"TTS mode: engine={a.tts_engine}")
        out_audio = out / ("tts.mp3" if a.out_mp3 else "tts.wav")
        r = run_tts(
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

    # ── Cover branch ──
    if not a.song:
        print(json.dumps({"ok": False, "error": "Please provide --song or --tts-text"}, ensure_ascii=False))
        sys.exit(2)

    if a.song.startswith(("http://", "https://")):
        song = download_source_audio(a.song, out)
    else:
        song = Path(a.song)
        if not song.exists():
            print(json.dumps({"ok": False, "error": f"Input not found: {song}"}, ensure_ascii=False))
            sys.exit(2)

    ff = shutil.which("ffmpeg") or str(BASE / "ffmpeg")
    work_src = out / "src.wav"
    if a.start >= 0 or a.duration > 0:
        cmd = [ff, "-y"]
        if a.start >= 0:
            cmd += ["-ss", str(a.start)]
        cmd += ["-i", str(song)]
        if a.duration > 0:
            cmd += ["-t", str(a.duration)]
        cmd += ["-ar", "44100", "-ac", "2", str(work_src)]
        run(cmd, "Clip source segment")
    elif a.chorus:
        start, dur = detect_chorus(song, a.chorus_seconds)
        log(f"Chorus segment: start={start:.1f}s, duration={dur:.1f}s")
        run([
            ff, "-y", "-ss", str(start), "-i", str(song),
            "-t", str(min(dur, a.chorus_seconds)),
            "-ar", "44100", "-ac", "2", str(work_src),
        ], "Extract chorus")
    else:
        run([ff, "-y", "-i", str(song), "-ar", "44100", "-ac", "2", str(work_src)], "Transcode input")

    # S3 key shift (full track)
    if abs(a.key) > 1e-6:
        shift_key(work_src, out / "src_shift.wav", a.key)
        work_src = out / "src_shift.wav"

    # S1/S2
    lead, inst, harm = separate_tracks(work_src, out, two_stage=not a.no_karaoke and not a.vocals_only)
    if a.vocals_only:
        inst, harm = None, None

    # S4 voice conversion
    model_path = MODELS / Path(a.model).name if (MODELS / Path(a.model).name).exists() else Path(a.model)
    lead_out = out / "lead_conv.wav"
    convert_voice(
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
    verdict = mix_and_master(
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
        run([ff, "-y", "-i", str(master), "-b:a", "320k", str(master_mp3)], "Export 320k MP3")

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
