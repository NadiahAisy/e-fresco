#!/usr/bin/env python3
"""calib_compute.py v2 - Tahap 1: kalibrasi komputasi lokal per kelas perangkat.

Model dan loop pelatihan identik dengan SoftmaxLinear.train_local (model.py S6),
numpy murni -> jalan di RPi4, laptop Windows, dan Termux/proot Ubuntu.

Mode grid (b = detik per sampel-epoch):
    python calib_compute.py grid --device laptop --out calib_laptop.csv

Mode sustain (daya bersih, pola idle-beban-idle; nyalakan logger daya dulu):
    python calib_compute.py sustain --device laptop --out sustain_laptop.json \
        --idle 180 --load 300
"""
import argparse
import os
import sys

# Jumlah thread BLAS harus diatur SEBELUM numpy diimpor.
_ap = argparse.ArgumentParser()
_ap.add_argument("mode", choices=["grid", "sustain"])
_ap.add_argument("--device", required=True)
_ap.add_argument("--out", required=True)
_ap.add_argument("--threads", type=int, default=1)
_ap.add_argument("--batch", type=int, default=32)
_ap.add_argument("--lr", type=float, default=0.01)
_ap.add_argument("--seed", type=int, default=0)
# grid
_ap.add_argument("--sizes", default="64,128,256,512,1024,2048")
_ap.add_argument("--epochs", default="1,5,10,20")
_ap.add_argument("--reps", type=int, default=5)
# sustain
_ap.add_argument("--idle", type=float, default=180.0, help="detik idle sebelum DAN sesudah beban")
_ap.add_argument("--load", type=float, default=300.0, help="detik beban berkelanjutan")
_ap.add_argument("--load_n", type=int, default=300, help="ukuran data per pemanggilan train_local")
_ap.add_argument("--load_epochs", type=int, default=10)
ARGS = _ap.parse_args()
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = str(ARGS.threads)

import csv
import json
import platform
import time
from datetime import datetime

import numpy as np

F, C = 561, 6


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def train_local(W, b, X, y, epochs, batch, lr, seed):
    """Salinan logika SoftmaxLinear.train_local (tanpa validasi input)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    for _ in range(epochs):
        idx = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, batch):
            bi = idx[s:s + batch]
            Xb, yb = X[bi], y[bi]
            p = softmax(Xb @ W + b)
            loss = float(-np.mean(np.log(np.clip(p[np.arange(len(yb)), yb], 1e-12, 1.0))))
            g = p.copy()
            g[np.arange(len(yb)), yb] -= 1.0
            g /= len(yb)
            W -= lr * (Xb.T @ g)
            b -= lr * np.sum(g, axis=0)
            tot += loss * len(yb)
    return W, b


def temp_c():
    try:
        return int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000
    except Exception:
        return float("nan")


def stamp():
    """Waktu unix + waktu lokal naif (format yang sama dengan HWiNFO/Termux)."""
    return {"t_unix": time.time(), "local": datetime.now().isoformat(timespec="milliseconds")}


def env_info():
    return {"device": ARGS.device, "threads": ARGS.threads, "batch": ARGS.batch,
            "ncpu": os.cpu_count() or 1, "numpy": np.__version__,
            "python": sys.version.split()[0], "platform": platform.platform()}


def fresh(rng):
    return (rng.normal(0, 0.01, (F, C)).astype(np.float32), np.zeros(C, dtype=np.float32))


def run_grid(a, rng):
    sizes = [int(x) for x in a.sizes.split(",")]
    epochs = [int(x) for x in a.epochs.split(",")]
    Xall = rng.standard_normal((max(sizes), F)).astype(np.float32)
    yall = rng.integers(0, C, max(sizes))
    W, b = fresh(rng)
    train_local(W, b, Xall[:512], yall[:512], 3, a.batch, a.lr, 0)  # pemanasan

    plan = [(n, e, r) for n in sizes for e in epochs for r in range(a.reps)]
    plan = [plan[i] for i in rng.permutation(len(plan))]
    info = env_info()
    cols = ["device", "n", "epochs", "rep", "batch", "threads", "steps", "nE",
            "wall_s", "cpu_s", "cores_busy", "util_frac", "temp0_c", "temp1_c",
            "ncpu", "numpy", "python", "platform", "t_unix_start"]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for k, (n, e, r) in enumerate(plan):
            W, b = fresh(rng)
            t0c, tu = temp_c(), time.time()
            c0, t0 = time.process_time(), time.perf_counter()
            train_local(W, b, Xall[:n], yall[:n], e, a.batch, a.lr, r)
            wall = time.perf_counter() - t0
            cpu = time.process_time() - c0
            w.writerow([a.device, n, e, r, a.batch, a.threads, e * -(-n // a.batch), n * e,
                        wall, cpu, cpu / wall, cpu / wall / info["ncpu"], t0c, temp_c(),
                        info["ncpu"], info["numpy"], info["python"], info["platform"], tu])
            f.flush()
            print(f"[{k + 1}/{len(plan)}] n={n:5d} E={e:2d} wall={wall * 1e3:8.2f} ms")


def run_sustain(a, rng):
    X = rng.standard_normal((a.load_n, F)).astype(np.float32)
    y = rng.integers(0, C, a.load_n)
    W, b = fresh(rng)
    train_local(W, b, X, y, 2, a.batch, a.lr, 0)  # pemanasan singkat
    marks = {"env": env_info(), "load_n": a.load_n, "load_epochs": a.load_epochs}

    print(f"IDLE-1 {a.idle:.0f} s ... jangan sentuh perangkat"); sys.stdout.flush()
    marks["idle1_start"] = stamp(); time.sleep(a.idle); marks["idle1_end"] = stamp()

    print(f"BEBAN {a.load:.0f} s"); sys.stdout.flush()
    marks["load_start"] = stamp()
    c0, t0, calls = time.process_time(), time.perf_counter(), 0
    while time.perf_counter() - t0 < a.load:
        W, b = fresh(rng)
        train_local(W, b, X, y, a.load_epochs, a.batch, a.lr, calls)
        calls += 1
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    marks["load_end"] = stamp()

    print(f"IDLE-2 {a.idle:.0f} s"); sys.stdout.flush()
    marks["idle2_start"] = stamp(); time.sleep(a.idle); marks["idle2_end"] = stamp()

    marks.update({"calls": calls, "load_wall_s": wall, "load_cpu_s": cpu,
                  "cores_busy": cpu / wall, "sample_epochs": calls * a.load_n * a.load_epochs,
                  "sec_per_sample_epoch_sustained": wall / (calls * a.load_n * a.load_epochs),
                  "temp_end_c": temp_c()})
    with open(a.out, "w") as f:
        json.dump(marks, f, indent=2)
    print(json.dumps({k: marks[k] for k in ("calls", "cores_busy", "sec_per_sample_epoch_sustained")}, indent=2))


def main():
    rng = np.random.default_rng(ARGS.seed)
    run_grid(ARGS, rng) if ARGS.mode == "grid" else run_sustain(ARGS, rng)


if __name__ == "__main__":
    main()