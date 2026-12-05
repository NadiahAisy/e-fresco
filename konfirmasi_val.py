"""konfirmasi_val.py - SPEC 9.34 (aturan 9.33 ii): run seed konfirmasi 2000-2029 SEKALI dengan
config hasil penyetelan pada data validasi (fresco_config_val.json). Metode, acuan, tau, anggaran,
n_floor dan isi catatan SAMA dengan konfirmasi.py (fungsi factories, q_stats, is_fresco dipakai
langsung dari konfirmasi.py). konfirmasi.json dan konfirmasi_raw_rilis/ tidak disentuh.
Di akhir, hash run metode non-FRESCO dan hash acuan dibandingkan dengan konfirmasi.json.
Menolak jalan bila keluaran sudah ada, folder mentah tidak kosong, config tidak cocok dengan
tune_dev_val.json, atau berkas terlacak belum di-commit."""
import gzip
import hashlib
import json
import os
import platform
import time

import numpy as np

import acuan as ac
import baselines as bl
import fl_loop as fl
import konfirmasi as kf
import metrik as mt
from inputs import load_inputs
from model import SoftmaxLinear
from schedule import build_schedule, load_latency_traces, merged_config

CONFIG, TUNE, TUNE_SHA16 = "fresco_config_val.json", "tune_dev_val.json", "9c19e4b0c016cf3e"
OUT, RAW_DIR = "konfirmasi_val.json", "konfirmasi_val_raw"
OLD = "konfirmasi.json"
SEEDS = kf.SEEDS


def load_config():
    raw = open(CONFIG, "rb").read().replace(b"\r\n", b"\n")
    cfg = json.loads(raw)
    tune_raw = open(TUNE, "rb").read().replace(b"\r\n", b"\n")
    ht = hashlib.sha256(tune_raw).hexdigest()
    if ht[:16] != TUNE_SHA16 or cfg.get("tune_dev_sha256") != ht:
        raise SystemExit(f"BERHENTI: {CONFIG} tidak berasal dari {TUNE} (sha {ht[:16]}).")
    c = json.loads(tune_raw)["chosen"]
    if (cfg["V"], cfg["gamma"], cfg["n_min"]) != (float(c["V"]), float(c["gamma"]), int(c["n_min"])):
        raise SystemExit("BERHENTI: V/gamma/n_min di config != tune_dev_val.json")
    return cfg, hashlib.sha256(raw).hexdigest()[:16]


def preflight():
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada; konfirmasi hanya SEKALI.")
    if os.path.isdir(RAW_DIR) and os.listdir(RAW_DIR):
        raise SystemExit(f"BERHENTI: {RAW_DIR} tidak kosong.")
    if not os.path.exists(OLD):
        raise SystemExit(f"BERHENTI: {OLD} tidak ada (dibutuhkan untuk pemeriksaan hash).")


def main():
    preflight()
    if kf.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    head = kf.git("rev-parse", "HEAD")
    cfg, cfg_sha16 = load_config()
    eb, ab = bl.load_fresco_params()
    if (float(eb), float(ab)) != (cfg["e_bar"], cfg["a_bar"]):
        raise SystemExit("BERHENTI: e_bar/a_bar di config != param_fresco")
    print(f"config: V={cfg['V']} gamma={cfg['gamma']} n_min={cfg['n_min']}  sha {cfg_sha16}")
    t_all = time.perf_counter()
    y, subj, cal = load_inputs(kf.DATA, kf.CALIB)
    X_tr, X_te, y_te = fl.load_arrays(kf.DATA, y, subj)
    y = np.asarray(y, dtype=np.int64)
    traces = load_latency_traces(cal, merged_config())
    fac = kf.factories(cal, traces, cfg)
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
            nf = int(cfg["n_min"]) if kf.is_fresco(name) else 1
            r = fl.run_federation(make(), sc, cal, traces, X_tr, y, subj, X_te, y_te,
                                  seed=seed, n_floor=nf)
            blob = gzip.compress(json.dumps(r, default=kf._np).encode("utf-8"), mtime=0)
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
                "queues": kf.q_stats(r), "hash": r["hash"],
                "raw_sha16": hashlib.sha256(blob).hexdigest()[:16]})
        print(f"seed {seed}  acuan {ev['accuracy']:.4f}  E* {ref['e_star']:3d}"
              f"  {time.perf_counter() - t0:6.1f} s  (total {time.perf_counter() - t_all:7.1f} s)")

    same = [a["hash"] == b["hash"] for a, b in zip(runs["fresco"], runs["fresco_latensi_last"])]
    print(f"hash fresco == fresco_latensi_last: {sum(same)}/{len(same)} seed")

    # pemeriksaan 9.34: yang tidak bergantung pada config FRESCO harus identik dengan konfirmasi.json
    with open(OLD, encoding="utf-8") as f:
        old = json.load(f)
    acuan_sama = [a["acuan_hash"] == b["acuan_hash"] for a, b in zip(ctxs, old["seeds_ctx"])]
    cek = {"acuan_hash_sama": sum(acuan_sama), "non_fresco": {}, "fresco_berubah": {}}
    for name in fac:
        if name not in old["runs"]:
            continue
        s = sum(a["hash"] == b["hash"] for a, b in zip(runs[name], old["runs"][name]))
        (cek["fresco_berubah"] if kf.is_fresco(name) else cek["non_fresco"])[name] = s
    print(f"hash acuan sama dengan {OLD}: {cek['acuan_hash_sama']}/{len(SEEDS)}")
    for name, s in cek["non_fresco"].items():
        print(f"  non-FRESCO {name:22s} hash sama {s}/{len(SEEDS)}")
    for name, s in cek["fresco_berubah"].items():
        print(f"  FRESCO     {name:22s} hash sama {s}/{len(SEEDS)} (diharapkan berubah)")
    if any(s != len(SEEDS) for s in cek["non_fresco"].values()) or cek["acuan_hash_sama"] != len(SEEDS):
        print("PERINGATAN: ada run non-FRESCO/acuan yang berbeda dari konfirmasi.json; dicatat, laporkan.")

    res = {"spec": "9.34", "git_head": head, "python": platform.python_version(),
           "numpy": np.__version__, "config": cfg, "config_sha16": cfg_sha16, "seeds": SEEDS,
           "utama": kf.UTAMA, "rujukan": kf.RUJUKAN, "methods": list(fac), "seeds_ctx": ctxs,
           "runs": runs, "fresco_eq_latensi_last": same, "cek_terhadap_konfirmasi": cek,
           "total_runtime_s": round(time.perf_counter() - t_all, 1)}
    text = json.dumps(res, ensure_ascii=False, indent=1, default=kf._np)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"selesai {res['total_runtime_s']} s; sha256 {OUT} "
          f"{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
