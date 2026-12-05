"""konfirmasi_r22.py - SPEC 9.37: run konfirmasi seed 2000-2029 SEKALI untuk tiga pembanding tambahan
(oldest_energy, wics, eacs_fl). Konteks seed (tau, anggaran, acc0) dari konfirmasi_val.json; hash acuan
diperiksa ulang. Keluaran konfirmasi_r22.json dan konfirmasi_r22_raw/."""
import gzip
import hashlib
import json
import os
import platform
import time

import numpy as np

import acuan as ac
import baselines_r22 as b2
import fl_loop as fl
import konfirmasi as kf
import konfirmasi_val as kv
import metrik as mt
from inputs import load_inputs
from schedule import build_schedule, load_latency_traces, merged_config

OUT, RAW_DIR = "konfirmasi_r22.json", "konfirmasi_r22_raw"
KVAL, KVAL_SHA16 = "konfirmasi_val.json", "3c1cb1d5acff1779"
TUNE = "tune_eacs_val.json"


def sha16(path):
    return hashlib.sha256(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def main():
    if os.path.exists(OUT) or (os.path.isdir(RAW_DIR) and os.listdir(RAW_DIR)):
        raise SystemExit("BERHENTI: keluaran sudah ada; konfirmasi hanya SEKALI.")
    if kf.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    if sha16(KVAL) != KVAL_SHA16:
        raise SystemExit(f"BERHENTI: sha {KVAL} berubah")
    cfg, cfg_sha = kv.load_config()
    K = json.load(open(KVAL, encoding="utf-8"))
    tune = json.load(open(TUNE, encoding="utf-8"))
    V = float(tune["chosen"]["V"])
    fac = b2.factories_r22(cfg["e_bar"], V)
    print(f"e_bar {cfg['e_bar']:.6f}  V EACS-FL {V}  ({TUNE} sha {sha16(TUNE)})")
    y, subj, cal = load_inputs(kf.DATA, kf.CALIB)
    X_tr, X_te, y_te = fl.load_arrays(kf.DATA, y, subj)
    y = np.asarray(y, dtype=np.int64)
    traces = load_latency_traces(cal, merged_config())
    os.makedirs(RAW_DIR, exist_ok=True)
    head, t_all = kf.git("rev-parse", "HEAD"), time.perf_counter()
    runs = {m: [] for m in fac}
    for i, seed in enumerate(kf.SEEDS):
        t0 = time.perf_counter()
        ctx = K["seeds_ctx"][i]
        sc = build_schedule(y, subj, traces, seed, {})
        ref = ac.central_reference(X_tr, y, sc, seed)
        if ctx["seed"] != seed or ref["hash"] != ctx["acuan_hash"]:
            raise SystemExit(f"BERHENTI: acuan seed {seed} tidak sama dengan {KVAL}")
        for name, make in fac.items():
            r = fl.run_federation(make(), sc, cal, traces, X_tr, y, subj, X_te, y_te, seed=seed, n_floor=1)
            blob = gzip.compress(json.dumps(r, default=kf._np).encode("utf-8"), mtime=0)
            with open(os.path.join(RAW_DIR, f"{name}__{seed}.json.gz"), "wb") as f:
                f.write(blob)
            rs = r["rounds"]
            sel_ms = [x["select_ms"] for x in rs]
            runs[name].append({
                "seed": seed, "n_floor": 1,
                "metrics": mt.run_metrics(r, ctx["acc0"], ctx["tau"], ctx["budget"], ctx["N"]),
                "acc": [float(x["accuracy"]) for x in rs],
                "round_energy": [float(x["round_energy_j"]) for x in rs],
                "select_ms_median": float(np.median(sel_ms)), "select_ms_max": float(max(sel_ms)),
                "hb_msgs": int(rs[-1]["hb_msgs"]), "hb_bytes": int(rs[-1]["hb_bytes"]),
                "queues": None, "hash": r["hash"], "raw_sha16": hashlib.sha256(blob).hexdigest()[:16]})
        print(f"seed {seed}  {time.perf_counter() - t0:6.1f} s  (total {time.perf_counter() - t_all:7.1f} s)")
    res = {"spec": "9.37", "git_head": head, "python": platform.python_version(), "config": cfg,
           "config_sha16": cfg_sha, "V_eacs": V, "tune_sha16": sha16(TUNE), "base": KVAL,
           "base_sha16": KVAL_SHA16, "seeds": kf.SEEDS, "methods": list(fac),
           "seeds_ctx": K["seeds_ctx"], "runs": runs, "total_runtime_s": round(time.perf_counter() - t_all, 1)}
    text = json.dumps(res, ensure_ascii=False, indent=1, default=kf._np)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"selesai {res['total_runtime_s']} s; sha256 {OUT} {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
