"""acuan_dev_val.py - SPEC 9.33: acuan terpusat seed dev 43-62 dievaluasi pada DATA VALIDASI.
Data validasi per seed = gabungan fl.resident_eval_rows (9.5a) 21 subjek latih: baris yang tidak
pernah dirilis ke buffer sampai T, tanpa tetangga langsung. Test resmi TIDAK dievaluasi.
Pemilihan E* (validasi silang subjek pada D_T, acuan.central_reference) tidak berubah; hash acuan
dibandingkan dengan acuan_dev.json sebagai pemeriksaan. Keluaran: acuan_dev_val.json.
Menolak jalan bila berkas terlacak belum di-commit atau keluaran sudah ada."""
import hashlib
import json
import os
import platform
import subprocess
import time

import numpy as np

import acuan as ac
import fl_loop as fl
from inputs import load_inputs
from schedule import build_schedule, load_latency_traces, merged_config

DATA, CALIB = r"data\UCI HAR Dataset", "calibration.json"
SEEDS = list(range(43, 63))
OLD = "acuan_dev.json"
OUT = "acuan_dev_val.json"


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def val_rows(sc, subj):
    """Baris validasi 9.33 (indeks global data latih)."""
    return np.concatenate(fl.resident_eval_rows(sc, subj)).astype(np.int64)


def main():
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada (tidak ditimpa).")
    head = git("rev-parse", "HEAD")
    t_all = time.perf_counter()
    y, subj, cal = load_inputs(DATA, CALIB)
    X_tr, _x_te, _y_te = fl.load_arrays(DATA, y, subj)
    del _x_te, _y_te                       # test resmi tidak dipakai (9.33)
    y = np.asarray(y, dtype=np.int64)
    traces = load_latency_traces(cal, merged_config())
    with open(OLD, encoding="utf-8") as f:
        old_hash = {int(r["seed"]): r["hash"] for r in json.load(f)["runs"]}

    runs = []
    for seed in SEEDS:
        t0 = time.perf_counter()
        sc = build_schedule(y, subj, traces, seed, {})
        ref = ac.central_reference(X_tr, y, sc, seed)
        rows = val_rows(sc, subj)
        ev = ac.evaluate_params(ref["params"], X_tr[rows], y[rows], X_tr, y, sc, subj)
        rec = {"seed": seed, "T": ref["T"], "n_rows": ref["n_rows"], "e_star": ref["e_star"],
               "hash": ref["hash"], "hash_sama_acuan_dev": ref["hash"] == old_hash.get(seed),
               "n_val": int(rows.size),
               "val_rows_sha16": hashlib.sha256(rows.tobytes()).hexdigest()[:16],
               "val_class_counts": np.bincount(y[rows], minlength=6).tolist(),
               "eval_e_star_val": {"accuracy": ev["accuracy"], "macro_f1": ev["macro_f1"]},
               "runtime_s": round(time.perf_counter() - t0, 1)}
        runs.append(rec)
        print(f"seed {seed}  E* {rec['e_star']:3d}  n_val {rec['n_val']:5d}  "
              f"acc_val {ev['accuracy']:.4f}  hash sama: {rec['hash_sama_acuan_dev']}  "
              f"{rec['runtime_s']:5.1f}s")

    if not all(r["hash_sama_acuan_dev"] for r in runs):
        print("PERINGATAN: hash acuan berbeda dengan acuan_dev.json pada sebagian seed.")
    acc = np.array([r["eval_e_star_val"]["accuracy"] for r in runs])
    print(f"akurasi acuan (validasi): median {np.median(acc):.4f}  min {acc.min():.4f}  maks {acc.max():.4f}")
    res = {"spec": "9.33", "git_head": head, "python": platform.python_version(),
           "numpy": np.__version__, "seeds": SEEDS, "runs": runs,
           "total_runtime_s": round(time.perf_counter() - t_all, 1)}
    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"selesai {res['total_runtime_s']} s; sha256 {OUT} "
          f"{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
