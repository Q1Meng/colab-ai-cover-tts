"""纯清唱后处理：把 DDSP 换声输出的干声做成可听的清唱成品。

为什么要单独一条链（不复用 mix.py）：
  mix.py 是**三轨混音母带**链，硬性要求 inst/lead/harm 三条轨齐全，
  里的 inst.carve（给伴奏让位）、glue 压缩、三轨求和这些步骤对纯人声没意义，
  硬套反而会把声音压扁。纯清唱只需要四件事：

    1. 高通 90Hz      —— 去掉换声模型带出来的低频隆隆声（实测 DDSP 输出最脏的段就在 20~80Hz）
    2. 去齿音         —— 合成齿音比真人尖，不压会很扎
    3. 轻度压缩       —— 清唱没有伴奏托底，动态过大会忽大忽小
    4. LUFS 归一+限幅 —— 和语音条响度对齐（-14 LUFS），峰值压到 -1 dBTP 防削波

用法：
  python vocals_only.py --src lead.wav --out master.wav [--target -14]
"""
import argparse
import json
import sys

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from pedalboard import (
    BrickwallLimiter,
    Compressor,
    HighpassFilter,
    HighShelfFilter,
    Pedalboard,
    PeakFilter,
)

SR = 44100

PARAMS = {
    "hpf_hz": 90.0,
    # 去齿音：5500Hz 附近窄带压 3dB，比全带压缩温和
    "deess_hz": 5500.0,
    "deess_db": -3.0,
    "deess_q": 1.2,
    # 清唱动态大：阈值 -18、比率 2.5:1，比混音链更积极一点
    "comp_thr_db": -18.0,
    "comp_ratio": 2.5,
    "comp_attack_ms": 10.0,
    "comp_release_ms": 150.0,
    # 轻微空气感（清唱容易闷）
    "air_hz": 9000.0,
    "air_db": 1.0,
    "ceiling_db": -1.0,
}


def load(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        import librosa
        y = librosa.resample(y.T, orig_sr=sr, target_sr=SR).T
    return y, SR


def process(y, sr, p=PARAMS):
    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=p["hpf_hz"]),
        PeakFilter(cutoff_frequency_hz=p["deess_hz"], gain_db=p["deess_db"], q=p["deess_q"]),
        Compressor(threshold_db=p["comp_thr_db"], ratio=p["comp_ratio"],
                   attack_ms=p["comp_attack_ms"], release_ms=p["comp_release_ms"]),
        HighShelfFilter(cutoff_frequency_hz=p["air_hz"], gain_db=p["air_db"], q=0.7),
    ])
    return np.asarray(board(y, sr), dtype=np.float32)


def normalize(y, sr, target_lufs, limiter, max_iter=4):
    meter = pyln.Meter(sr)
    cur = np.asarray(y, dtype=np.float32)
    hist = []
    for i in range(max_iter):
        lufs = float(meter.integrated_loudness(cur.astype(np.float64)))
        delta = target_lufs - lufs
        hist.append({"iter": i, "lufs_in": round(lufs, 2), "delta_db": round(delta, 3)})
        if abs(delta) < 0.05:
            break
        cur = (cur * (10.0 ** (delta / 20.0))).astype(np.float32)
        cur = np.asarray(limiter(cur, sr), dtype=np.float32)
    hist.append({"iter": "final", "lufs": round(float(meter.integrated_loudness(cur.astype(np.float64))), 2)})
    return cur, hist


def metrics(y, sr):
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    try:
        lufs = round(float(pyln.Meter(sr).integrated_loudness(y.astype(np.float64))), 2)
    except Exception:
        lufs = None
    return {
        "peak_db": round(20 * np.log10(max(peak, 1e-12)), 2),
        "rms_db": round(20 * np.log10(max(rms, 1e-12)), 2),
        "lufs": lufs,
        "crest_db": round(20 * np.log10(max(peak, 1e-12)) - 20 * np.log10(max(rms, 1e-12)), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=float, default=-14.0, dest="target_lufs")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    y, sr = load(a.src)
    before = metrics(y, sr)

    y2 = process(y, sr)
    limiter = Pedalboard([
        BrickwallLimiter(ceiling_db=PARAMS["ceiling_db"], release_ms=100.0,
                         lookahead_ms=2.0, true_peak=True),
    ])
    out, hist = normalize(y2, sr, a.target_lufs, limiter)
    after = metrics(out, sr)

    sf.write(a.out, out, SR, subtype="PCM_24")
    report = {
        "src": a.src,
        "out": a.out,
        "seconds": round(len(out) / SR, 2),
        "before": before,
        "after": after,
        "normalize": hist,
        "params": PARAMS,
        "target_lufs": a.target_lufs,
    }
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
        sys.exit(1)
