"""pilot_acuan.py - Tahap 5 langkah 1, pengukuran desain [UKUR-pilot].
Kurva latih acuan terpusat (SPEC 5) pada seed dev 43 untuk MEMILIH aturan jumlah epoch.
HANYA data latih: X_te/y_te dibuang segera setelah load_arrays; tidak ada metrik test."""
import hashlib
import json
import time

import numpy as np

import fl_loop as fl
from config import LEARNING_RATE, LOCAL_BATCH_SIZE
from inputs import load_inputs
from model import SoftmaxLinear
from schedule import build_schedule, load_latency_traces, merged_config

DATA, CALIB = r"data\UCI HAR Dataset", "calibration.json"
SEED = 43
E_MAX = 500
OUT = "pilot_acuan.json"
TAMPIL = [0, 1, 2, 5, 10, 20, 50, 100, 150, 200, 300, 400, 500]


def main():
    t_all = time.perf_counter()
    y, subj, cal = load_inputs(DATA, CALIB)
    X_tr, X_te, y_te = fl.load_arrays(DATA, y, subj)
    del X_te, y_te
    traces = load_latency_traces(cal, merged_config())
    sc = build_schedule(y, subj, traces, SEED, {})
    T, N = int(sc.T), len(sc.release_rows)

    n = np.asarray(sc.n)
    n_monoton = bool(np.all(np.diff(n, axis=0) >= 0))
    rows = np.concatenate([sc.buffer_rows(i, T) for i in range(N)]).astype(np.int64)
    rows_unik = bool(np.unique(rows).size == rows.size)
    Xd, yd = X_tr[rows], np.asarray(y)[rows].astype(np.int64)
    kelas = np.bincount(yd, minlength=6).tolist()
    print(f"T={T} N={N} |D_T|={rows.size} dari {len(y)} baris latih; "
          f"n monoton: {n_monoton}; baris unik: {rows_unik}; kelas: {kelas}")

    model = SoftmaxLinear(seed=SEED)
    seed_c = SEED + 1000 * (T + 1)
    kurva = []

    def catat(e):
        ev = model.evaluate(Xd, yd)
        kurva.append({"epoch": e, "loss": float(ev["loss"]), "acc": float(ev["accuracy"]),
                      "w_norm": float(np.linalg.norm(model.W))})

    catat(0)
    for e in range(1, E_MAX + 1):
        model.train_local(Xd, yd, epochs=1, batch_size=LOCAL_BATCH_SIZE,
                          learning_rate=LEARNING_RATE, seed=seed_c + e)
        catat(e)

    print(f"{'epoch':>5} {'loss':>9} {'acc':>7} {'w_norm':>8} {'dL5_rel':>9}")
    for e in TAMPIL:
        r = kurva[e]
        d5 = (kurva[e - 5]["loss"] - r["loss"]) / kurva[e - 5]["loss"] if e >= 5 else float("nan")
        print(f"{e:5d} {r['loss']:9.5f} {r['acc']:7.4f} {r['w_norm']:8.3f} {d5:9.2e}")

    res = {"seed": SEED, "T": T, "N": N, "n_rows": int(rows.size), "n_train_total": int(len(y)),
           "n_monotone": n_monoton, "rows_unique": rows_unik, "class_counts": kelas,
           "seed_c": seed_c, "lr": LEARNING_RATE, "batch": LOCAL_BATCH_SIZE, "e_max": E_MAX,
           "rows_sha16": hashlib.sha256(rows.tobytes()).hexdigest()[:16],
           "curve": kurva, "runtime_s": round(time.perf_counter() - t_all, 1)}
    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"runtime {res['runtime_s']} s; sha256 {OUT} "
          f"{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()