#!/usr/bin/env python3
"""analyze_power.py - Tahap 1: log daya + penanda sustain -> daya bersih per kelas.

Laptop (HWiNFO):
    python analyze_power.py --kind hwinfo --log laptop_power_sustain.CSV \
        --markers sustain_laptop.json --device laptop --out power_laptop.json
Ponsel (Termux:API):
    python analyze_power.py --kind termux --log baterai_sustain.csv \
        --markers sustain_phone.json --device phone --out power_phone.json
Tanpa penanda (dua file terpisah, hanya untuk angka sementara):
    python analyze_power.py --kind hwinfo --idle_log idle.CSV --load_log aktif.CSV ...
"""
import argparse
import io
import json

import numpy as np
import pandas as pd


def load_hwinfo(path):
    raw = open(path, encoding="latin-1").read().splitlines()
    body = [l for l in raw[1:] if l[:1].isdigit()]          # buang baris footer HWiNFO
    d = pd.read_csv(io.StringIO("\n".join([raw[0]] + body)), low_memory=False)
    d.columns = [c.strip('"') for c in d.columns]
    out = pd.DataFrame({
        "ts": pd.to_datetime(d["Date"] + " " + d["Time"], format="%d.%m.%Y %H:%M:%S.%f"),
        "p_w": pd.to_numeric(d["CPU Package Power [W]"], errors="coerce"),
        "cpu_usage_pct": pd.to_numeric(d["Total CPU Usage [%]"], errors="coerce"),
    })
    return out, {"signal": "CPU Package Power [W] (RAPL via HWiNFO)"}


def load_termux(path):
    d = pd.read_csv(path)
    v = d["voltage_mV"] / 1e3
    out = pd.DataFrame({
        "ts": pd.to_datetime(d["timestamp"]),
        # Utama: arus rata-rata fuel gauge. Arus sesaat ikut mengukur lonjakan
        # akibat pemanggilan termux-battery-status itu sendiri (efek pengamat).
        "p_w": v * (-d["current_average_uA"]) / 1e6,
        "p_inst_w": v * (-d["current_uA"]) / 1e6,
        "plugged": d["plugged"].astype(str),
    })
    if (out["plugged"] != "UNPLUGGED").any():
        raise SystemExit("Log berisi sampel saat dicas -> ulangi pengukuran tanpa charger.")
    return out, {"signal": "voltage_mV x current_average_uA (BatteryManager CURRENT_AVERAGE)",
                 "secondary": "voltage_mV x current_uA (CURRENT_NOW, sesaat)"}


def window(d, start, end, trim_head, trim_tail):
    s = pd.Timestamp(start) + pd.Timedelta(seconds=trim_head)
    e = pd.Timestamp(end) - pd.Timedelta(seconds=trim_tail)
    return d[(d["ts"] >= s) & (d["ts"] <= e)].copy()


def block_boot_diff(a, b, col, n_boot, rng, block_s=10.0):
    """CI 95% selisih median (beban - idle) dengan block bootstrap 10 detik."""
    def blocks(x):
        k = ((x["ts"] - x["ts"].min()).dt.total_seconds() // block_s).astype(int)
        return [g[col].dropna().to_numpy() for _, g in x.groupby(k)]
    ba, bb = blocks(a), blocks(b)
    diffs = []
    for _ in range(n_boot):
        ra = np.concatenate([ba[i] for i in rng.integers(0, len(ba), len(ba))])
        rb = np.concatenate([bb[i] for i in rng.integers(0, len(bb), len(bb))])
        diffs.append(np.median(ra) - np.median(rb))
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def summ(x, col):
    v = x[col].dropna()
    return {"n": int(len(v)), "median_w": float(v.median()), "mean_w": float(v.mean()),
            "p10_w": float(v.quantile(.1)), "p90_w": float(v.quantile(.9)),
            "dur_s": float((x["ts"].max() - x["ts"].min()).total_seconds()) if len(x) else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["hwinfo", "termux"], required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--log"); ap.add_argument("--markers")
    ap.add_argument("--idle_log"); ap.add_argument("--load_log")
    ap.add_argument("--trim_head", type=float, default=None,
                    help="detik dibuang di awal fase (default: hwinfo 15, termux 90)")
    ap.add_argument("--trim_tail", type=float, default=5.0)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    loader = load_hwinfo if a.kind == "hwinfo" else load_termux
    th = a.trim_head if a.trim_head is not None else (15.0 if a.kind == "hwinfo" else 90.0)

    res = {"device": a.device, "kind": a.kind, "trim_head_s": th, "trim_tail_s": a.trim_tail}
    if a.markers:
        d, meta = loader(a.log)
        m = json.load(open(a.markers))
        i1 = window(d, m["idle1_start"]["local"], m["idle1_end"]["local"], th, a.trim_tail)
        ld = window(d, m["load_start"]["local"], m["load_end"]["local"], th, a.trim_tail)
        i2 = window(d, m["idle2_start"]["local"], m["idle2_end"]["local"], th, a.trim_tail)
        idle = pd.concat([i1, i2])
        res.update({"design": "idle-beban-idle, satu log", "idle1": summ(i1, "p_w"),
                    "idle2": summ(i2, "p_w"),
                    "idle_drift_w": summ(i2, "p_w")["median_w"] - summ(i1, "p_w")["median_w"],
                    "load_cores_busy": m.get("cores_busy"),
                    "load_threads": m["env"]["threads"],
                    "load_sec_per_sample_epoch": m.get("sec_per_sample_epoch_sustained")})
    else:
        idle, meta = loader(a.idle_log)
        ld, _ = loader(a.load_log)
        res["design"] = "dua log terpisah (SEMENTARA: tidak ada penanda beban)"
    res.update(meta)
    res["idle"], res["load"] = summ(idle, "p_w"), summ(ld, "p_w")
    res["p_net_w"] = res["load"]["median_w"] - res["idle"]["median_w"]
    res["p_net_ci95_w"] = block_boot_diff(ld, idle, "p_w", a.n_boot, rng)
    if "cpu_usage_pct" in ld:
        res["load_cpu_usage_pct_median"] = float(ld["cpu_usage_pct"].median())
        res["idle_cpu_usage_pct_median"] = float(idle["cpu_usage_pct"].median())
    if "p_inst_w" in ld:
        res["p_net_inst_w"] = float(ld["p_inst_w"].median() - idle["p_inst_w"].median())
    with open(a.out, "w") as f:
        json.dump({a.device: res}, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()