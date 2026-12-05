"""konfirmasi.py - Tahap 6.5: run seed konfirmasi 2000-2029 SEKALI (SPEC 5, 5.2, 9.16, 9.17).
Menolak jalan bila konfirmasi.json sudah ada, folder data mentah (RAW_DIR) tidak kosong,
config tidak cocok, atau berkas terlacak belum di-commit."""
import gzip
import hashlib
import json
import os
import platform
import subprocess
import time

import numpy as np

import acuan as ac
import baselines as bl
import fl_loop as fl
import metrik as mt
from inputs import load_inputs
from model import SoftmaxLinear
from schedule import build_schedule, load_latency_traces, merged_config

DATA, CALIB = r"data\UCI HAR Dataset", "calibration.json"
CONFIG, CONFIG_SHA16 = "fresco_config.json", "77594539e9c9c05b"
OUT, RAW_DIR = "konfirmasi.json", "konfirmasi_raw_rilis"
SEEDS = list(range(2000, 2030))
LEGACY = ["energy_only_cs", "latency_only_cs", "fixed_weight_cs", "adaptive_weight"]
UTAMA = ["random_selection", *LEGACY, "rpow_d10", "oort", "yang_aou"]
RUJUKAN = ["no_selection", "oracle_fixed_weight"]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def load_config():
    raw = open(CONFIG, "rb").read().replace(b"\r\n", b"\n")
    h = hashlib.sha256(raw).hexdigest()[:16]
    if h != CONFIG_SHA16:
        raise SystemExit(f"BERHENTI: sha256 {CONFIG} {h} != {CONFIG_SHA16}")
    return json.loads(raw)


def preflight():
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada; konfirmasi hanya SEKALI.")
    if os.path.isdir(RAW_DIR) and os.listdir(RAW_DIR):
        raise SystemExit(f"BERHENTI: {RAW_DIR} tidak kosong.")


def factories(cal, traces, cfg):
    eb, ab = cfg["e_bar"], cfg["a_bar"]
    kw = {"V": cfg["V"], "gamma": cfg["gamma"]}
    f = {"random_selection": fl.RandomSelection, "no_selection": fl.NoSelection}
    for m in LEGACY:
        f[m] = lambda m=m: bl.LegacyCS(m)
    f.update({
        "oracle_fixed_weight": bl.OracleFixedWeight,
        "rpow_d10": bl.PowerOfChoiceRpowD,
        "oort": lambda: bl.Oort(cal, traces, fl.LOCAL_EPOCHS),
        "yang_aou": lambda: bl.YangAoU(traces),
    })
    for name in bl.fresco_variants(traces, eb, ab, **kw):
        f[name] = lambda name=name: bl.fresco_variants(traces, eb, ab, **kw)[name]
    f["fresco_V2"] = lambda: bl.FRESCO(traces, eb, ab, variant="V2", name="fresco_V2", **kw)
    return f


def is_fresco(name):
    return name.startswith("fresco")


def q_stats(run):
    qs = [r["queues"] for r in run["rounds"] if r.get("queues") and "Q" in r["queues"]]
    if not qs:
        return None
    Q = np.array([q["Q"] for q in qs], dtype=np.float64)
    Z = np.array([q["Z"] for q in qs], dtype=np.float64)
    last = Q[-48:]
    slope = float(np.polyfit(np.arange(last.size), last, 1)[0]) if last.size > 1 else float("nan")
    return {"Q_max": float(Q.max()), "Q_T": float(Q[-1]), "Q_frac_pos": float(np.mean(Q > 0)),
            "Q_slope_last48": slope, "Z_max": float(Z.max()), "Z_mean_T": float(Z[-1].mean())}


def _np(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"tidak bisa diserialisasi: {type(o)}")


def main():
    preflight()
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    head = git("rev-parse", "HEAD")
    cfg = load_config()
    eb, ab = bl.load_fresco_params()
    if (float(eb), float(ab)) != (cfg["e_bar"], cfg["a_bar"]):
        raise SystemExit("BERHENTI: e_bar/a_bar di config != param_fresco")
    t_all = time.perf_counter()
    y, subj, cal = load_inputs(DATA, CALIB)
    X_tr, X_te, y_te = fl.load_arrays(DATA, y, subj)
    y = np.asarray(y, dtype=np.int64)
    traces = load_latency_traces(cal, merged_config())
    fac = factories(cal, traces, cfg)
    os.makedirs(RAW_DIR, exist_ok=True)

    ctxs, runs = [], {name: [] for name in fac}
    for seed in SEEDS:
        t0 = time.perf_counter()
        sc = build_schedule(y, subj, traces, seed, {})
        T, N = int(sc.T), len(sc.release_rows)
        ref = ac.central_reference(X_tr, y, sc, seed)
        ev = ac.evaluate_params(ref["params"], X_te, y_te, X_tr, y, sc, subj)
        ev_arg = ac.evaluate_params(ref["params_argmax"], X_te, y_te, X_tr, y, sc, subj)
        acc0 = ac.evaluate_params(SoftmaxLinear(seed=seed).get_parameters(), X_te, y_te,
                                  X_tr, y, sc, subj)["accuracy"]
        ctx = {"seed": seed, "T": T, "N": N, "acc_acuan": ev["accuracy"],
               "acc_acuan_argmax": ev_arg["accuracy"], "acuan_eval": ev,
               "e_star": ref["e_star"], "e_argmax": ref["e_argmax"], "acuan_hash": ref["hash"],
               "acc0": float(acc0), "tau": cfg["rho"] * ev["accuracy"], "budget": T * cfg["e_bar"]}
        ctxs.append(ctx)
        for name, make in fac.items():
            nf = int(cfg["n_min"]) if is_fresco(name) else 1
            r = fl.run_federation(make(), sc, cal, traces, X_tr, y, subj, X_te, y_te,
                                  seed=seed, n_floor=nf)
            blob = gzip.compress(json.dumps(r, default=_np).encode("utf-8"), mtime=0)
            with open(os.path.join(RAW_DIR, f"{name}__{seed}.json.gz"), "wb") as f:
                f.write(blob)
            rs = r["rounds"]
            sel_ms = [x["select_ms"] for x in rs]
            runs[name].append({
                "seed": seed, "n_floor": nf,
                "metrics": mt.run_metrics(r, ctx["acc0"], ctx["tau"], ctx["budget"], N),
                "acc": [float(x["accuracy"]) for x in rs],
                "round_energy": [float(x["round_energy_j"]) for x in rs],
                "select_ms_median": float(np.median(sel_ms)), "select_ms_max": float(max(sel_ms)),
                "hb_msgs": int(rs[-1]["hb_msgs"]), "hb_bytes": int(rs[-1]["hb_bytes"]),
                "queues": q_stats(r), "hash": r["hash"],
                "raw_sha16": hashlib.sha256(blob).hexdigest()[:16]})
        print(f"seed {seed}  acuan {ev['accuracy']:.4f}  E* {ref['e_star']:3d}"
              f"  {time.perf_counter() - t0:6.1f} s  (total {time.perf_counter() - t_all:7.1f} s)")

    same = [a["hash"] == b["hash"] for a, b in zip(runs["fresco"], runs["fresco_latensi_last"])]
    print(f"hash fresco == fresco_latensi_last: {sum(same)}/{len(same)} seed")
    res = {"git_head": head, "python": platform.python_version(), "numpy": np.__version__,
           "config": cfg, "config_sha16": CONFIG_SHA16, "seeds": SEEDS, "utama": UTAMA,
           "rujukan": RUJUKAN, "methods": list(fac), "seeds_ctx": ctxs, "runs": runs,
           "fresco_eq_latensi_last": same, "total_runtime_s": round(time.perf_counter() - t_all, 1)}
    text = json.dumps(res, ensure_ascii=False, indent=1, default=_np)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"selesai {res['total_runtime_s']} s; sha256 {OUT} "
          f"{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()