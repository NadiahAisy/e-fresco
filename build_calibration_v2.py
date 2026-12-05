#!/usr/bin/env python3
"""build_calibration.py v2 - Tahap 1: log perangkat -> calibration.json.

Contoh:
    python build_calibration.py \
        --compute calib_rpi4.csv calib_laptop.csv calib_phone.csv \
        --latency lat_laptop_near_rpi5_router_8m.csv:primary \
                  lat_rpi4_near_rpi5_router_8m.csv:primary \
                  lat_phone_near_rpi5_router_8m.csv:primary \
                  ph_P1_idle_screenon.csv:idle_pair_B ph_P1_aktif_screenon.csv:active_pair_B \
                  ph_P1_idle3.csv:idle_pair_A ph_P1_aktif2.csv:active_pair_A \
                  lat_phone_wifi_same_test.csv:comparison \
        --power power_laptop.json power_phone.json power_rpi4_literature.json \
        --out calibration.json

Tag latensi bebas; 'primary' = jejak utama simulasi untuk kelas itu.
"""
import argparse
import hashlib
import json
import os
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROLE = {  # perangkat fisik -> kelas peran dalam skenario fasilitas lansia
    "phone": "wearable",
    "rpi4": "room_hub",
    "laptop": "caregiver_pc",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def ols(x, t):
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    res = t - A @ coef
    r2 = 1 - (res @ res) / np.sum((t - t.mean()) ** 2)
    return coef, r2


def compute_block(df, n_boot, rng):
    x, t = df["nE"].to_numpy(float), df["wall_s"].to_numpy(float)
    coef, r2 = ols(x, t)
    boots = np.array([ols(x[i], t[i])[0] for i in
                      (rng.integers(0, len(t), len(t)) for _ in range(n_boot))])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    # Variasi antar-ulangan pada titik desain yang sama = noise pengukuran,
    # BUKAN variasi antar-perangkat dalam satu kelas.
    cv = df.groupby(["n", "epochs"])["wall_s"].agg(lambda s: s.std(ddof=1) / s.mean())
    plat = str(df["platform"].iloc[0])
    return {
        "sec_per_sample_epoch": {"est": coef[1], "ci95": [lo[1], hi[1]]},
        "overhead_s": {"est": coef[0], "ci95": [lo[0], hi[0]]},
        "r2": r2,
        # Agregat: di Windows process_time() bergranularitas ~15,6 ms sehingga
        # cores_busy per percobaan (milidetik) tidak bermakna.
        "cores_busy_aggregate": float(df["cpu_s"].sum() / df["wall_s"].sum()),
        "cores_busy_per_trial_valid": not plat.startswith("Windows"),
        "ncpu": int(df["ncpu"].iloc[0]),
        "rep_cv_median": float(cv.median()),
        "batch": int(df["batch"].iloc[0]),
        "threads": int(df["threads"].iloc[0]),
        "n_trials": int(len(df)),
        "platform": plat,
        "numpy": str(df["numpy"].iloc[0]),
    }


def latency_stats(L):
    med = float(np.median(L))
    spike = L > 3 * med                     # lonjakan: > 3x median
    body = np.log(L[~spike])
    return {
        "n": int(len(L)), "median_ms": med, "mean_ms": float(L.mean()),
        "p90_ms": float(np.percentile(L, 90)), "max_ms": float(L.max()),
        "lognormal_body": {"mu": float(body.mean()), "sigma": float(body.std(ddof=1))},
        "spike_prob": float(spike.mean()),
        "spike_median_ms": float(np.median(L[spike])) if spike.any() else None,
    }


def lag1(x):
    return float(np.corrcoef(x[:-1], x[1:])[0, 1]) if len(x) >= 5 else None


def latency_probe(path, tag):
    """Format probe_positions.py: device_type,position,t_unix,latency_ms,payload_kb,ok"""
    d = pd.read_csv(path).sort_values("t_unix")
    ok = d[d["ok"] == 1]
    L = ok["latency_ms"].to_numpy(float)
    blk = ((ok["t_unix"] - ok["t_unix"].min()) // 10).astype(int)
    bm = np.log(ok.groupby(blk)["latency_ms"].median().to_numpy())
    loc = lambda t: datetime.fromtimestamp(t).isoformat(timespec="seconds")
    s = latency_stats(L)
    s.update({
        "tag": tag, "file": os.path.basename(path), "position": str(d["position"].iloc[0]),
        "success_rate": float(d["ok"].mean()),
        "interval_median_s": float(d["t_unix"].diff().median()),
        "start_local": loc(d["t_unix"].min()), "end_local": loc(d["t_unix"].max()),
        "payload_kib": float(d["payload_kb"].iloc[0]),
        "lag1_logcorr_probe": lag1(np.log(L)),
        "lag1_logcorr_10s_blocks": lag1(bm),
        "definition": "satu probe: TCP connect + kirim payload + terima echo (probe_positions.py)",
        "trace_ms": [round(float(v), 3) for v in L],   # untuk simulasi trace-driven
    })
    return str(d["device_type"].iloc[0]), s


def latency_legacy(path):
    """Format log real-device lama (all_client_device_profiles.csv)."""
    df = pd.read_csv(path)
    if "profile_valid" in df:
        df = df[df["profile_valid"].astype(str) == "True"]
    out = []
    for dev, g in df.groupby("device_type"):
        g = g.sort_values(["run_name", "round"])
        L = g["latency_ms"].to_numpy(float)
        L = L[np.isfinite(L) & (L > 0)]
        s = latency_stats(L)
        s.update({"tag": "legacy_fl_rounds", "file": os.path.basename(path),
                  "definition": "rerata 3 probe per ronde FL (monitoring.py lama)",
                  "lag1_logcorr_rounds": [lag1(np.log(r["latency_ms"].to_numpy(float)))
                                          for _, r in g.groupby("run_name")]})
        out.append((dev, s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", nargs="*", default=[])
    ap.add_argument("--latency", nargs="*", default=[], help="FILE[:tag]")
    ap.add_argument("--latency_legacy", nargs="*", default=[])
    ap.add_argument("--power", nargs="*", default=[], help="JSON dari analyze_power.py / literatur")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    lat_files = [(s.rsplit(":", 1) + ["primary"])[:2] if ":" in s and not os.path.exists(s)
                 else [s, "primary"] for s in a.latency]
    paths = a.compute + [p for p, _ in lat_files] + a.latency_legacy + a.power
    out = {
        "schema": "calibration/v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "builder": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "seed": a.seed, "n_boot": a.n_boot},
        "inputs": {os.path.basename(p): sha256(p) for p in paths},
        "role_map": ROLE,
        "classes": {},
    }

    def cls(dev):
        return out["classes"].setdefault(ROLE.get(dev, dev), {"device": dev})

    for p in a.compute:
        df = pd.read_csv(p)
        for dev, g in df.groupby("device"):
            cls(dev)["compute"] = compute_block(g, a.n_boot, rng)
    for p, tag in lat_files:
        dev, s = latency_probe(p, tag)
        cls(dev).setdefault("latency", []).append(s)
    for p in a.latency_legacy:
        for dev, s in latency_legacy(p):
            cls(dev).setdefault("latency", []).append(s)
    for p in a.power:
        for dev, pw in json.load(open(p)).items():
            cls(dev)["power"] = pw

    # Energi per sampel-epoch = P_net x b. Jika daya terukur dengan mode sustain,
    # b diambil dari JENDELA YANG SAMA (sustain), karena DVFS/penjadwal mengubah
    # frekuensi CPU pada beban berkelanjutan; P dan t harus berasal dari kondisi
    # yang sama. b grid tetap dipakai untuk WAKTU komputasi per ronde (beban singkat).
    for c in out["classes"].values():
        if "compute" in c and "power" in c and "p_net_w" in c["power"]:
            pw = c["power"]
            b_grid = c["compute"]["sec_per_sample_epoch"]["est"]
            b_sus = pw.get("load_sec_per_sample_epoch")
            b_e = b_sus if b_sus else b_grid
            c["energy_j_per_sample_epoch"] = pw["p_net_w"] * b_e
            c["energy_pairing"] = ("P_net x b_sustain (jendela sama)" if b_sus
                                   else "P_net x b_grid (daya literatur/tanpa sustain)")
            if b_sus:
                c["b_sustain_over_grid"] = b_sus / b_grid
            if "p_net_ci95_w" in pw:
                c["energy_j_per_sample_epoch_ci95"] = [x * b_e for x in pw["p_net_ci95_w"]]
            elif "p_net_range_w" in pw:
                c["energy_j_per_sample_epoch_range"] = [x * b_e for x in pw["p_net_range_w"]]

    out["missing"] = [f"{c}.{k}" for c, v in out["classes"].items()
                      for k in ("compute", "latency", "power") if k not in v]
    out["no_primary_latency"] = [c for c, v in out["classes"].items()
                                 if not any(s.get("tag") == "primary" for s in v.get("latency", []))]
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2, default=float)

    print(f"{'kelas':13s} {'b (us)':>8s} {'CI95':>17s} {'R2':>6s} {'busy':>5s} "
          f"{'lat med':>8s} {'p90':>7s} {'spike':>6s} {'P_net W':>8s} {'uJ/s-e':>7s}")
    for k, c in out["classes"].items():
        cp = c.get("compute", {}); pr = next((s for s in c.get("latency", []) if s.get("tag") == "primary"), {})
        b = cp.get("sec_per_sample_epoch", {})
        ci = b.get("ci95", [np.nan, np.nan])
        print(f"{k:13s} {b.get('est', np.nan) * 1e6:8.3f} [{ci[0] * 1e6:6.3f},{ci[1] * 1e6:6.3f}] "
              f"{cp.get('r2', np.nan):6.4f} {cp.get('cores_busy_aggregate', np.nan):5.2f} "
              f"{pr.get('median_ms', np.nan):8.1f} {pr.get('p90_ms', np.nan):7.1f} "
              f"{pr.get('spike_prob', np.nan):6.3f} {c.get('power', {}).get('p_net_w', np.nan):8.3f} "
              f"{c.get('energy_j_per_sample_epoch', np.nan) * 1e6:7.2f}")
    print("BELUM ADA:", out["missing"] or "-", "| tanpa latensi primary:", out["no_primary_latency"] or "-")


if __name__ == "__main__":
    main()