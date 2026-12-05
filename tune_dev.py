"""tune_dev.py - SPEC 5.3: penyetelan V, gamma, n_min FRESCO pada seed dev 43-62.
Ditulis di Tahap 5, DIJALANKAN di Tahap 6. Menolak jalan bila berkas terlacak belum di-commit."""
import hashlib
import json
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
ACUAN = "acuan_dev.json"
OUT = "tune_dev.json"
SEEDS = list(range(43, 63))
GRID_V = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
GRID_GAMMA = [0.0, 0.1, 0.3, 1.0]
GRID_NMIN = [1, 4, 8, 16]
RHO = 0.95           # SPEC 5.2
DELTA = 0.01         # SPEC 5.2 (1 pp)
TIE_M2 = 0.002       # SPEC 5.3 (0,2 pp)
BOOT_KEY = 5301      # SPEC 5.3


def grid():
    """Urutan tetap; indeks konfigurasi dipakai sebagai kunci RNG bootstrap."""
    return [(V, g, n) for V in GRID_V for g in GRID_GAMMA for n in GRID_NMIN]


def load_env():
    y, subj, cal = load_inputs(DATA, CALIB)
    X_tr, X_te, y_te = fl.load_arrays(DATA, y, subj)
    traces = load_latency_traces(cal, merged_config())
    eb, ab = bl.load_fresco_params()
    with open(ACUAN, encoding="utf-8") as f:
        acu = {int(r["seed"]): float(r["eval_e_star"]["accuracy"]) for r in json.load(f)["runs"]}
    return {"y": np.asarray(y, dtype=np.int64), "subj": subj, "cal": cal, "traces": traces,
            "X_tr": X_tr, "X_te": X_te, "y_te": y_te, "eb": float(eb), "ab": float(ab),
            "acuan": acu}


def seed_context(env, seed):
    sc = build_schedule(env["y"], env["subj"], env["traces"], seed, {})
    acc0 = ac.evaluate_params(SoftmaxLinear(seed=seed).get_parameters(), env["X_te"], env["y_te"],
                              env["X_tr"], env["y"], sc, env["subj"])["accuracy"]
    return {"seed": seed, "sc": sc, "acc0": float(acc0), "tau": RHO * env["acuan"][seed],
            "budget": int(sc.T) * env["eb"], "N": len(sc.release_rows)}


def run_one(env, ctx, selector, n_floor, num_rounds=None):
    r = fl.run_federation(selector, ctx["sc"], env["cal"], env["traces"], env["X_tr"], env["y"],
                          env["subj"], env["X_te"], env["y_te"], seed=ctx["seed"],
                          num_rounds=num_rounds, n_floor=int(n_floor))
    return mt.run_metrics(r, ctx["acc0"], ctx["tau"], ctx["budget"], ctx["N"]), r


def summarize(cfg_runs, ctrl_runs, idx):
    """Ringkasan satu konfigurasi terhadap kebijakan acuan tuning (bobot tetap + heartbeat),
    atas seed (urutan seed sama). Acuan ini hanya dipakai untuk memilih V, gamma, n_min;
    bukan pembanding di naskah."""
    d_acc = [c["acc_final"] - k["acc_final"] for c, k in zip(cfg_runs, ctrl_runs)]
    ok, (lo, hi) = mt.noninferior(d_acc, DELTA, np.random.default_rng([BOOT_KEY, int(idx)]))
    d_m2 = [c["m2"]["acc"] - k["m2"]["acc"] for c, k in zip(cfg_runs, ctrl_runs)]
    cmp = [mt.compare_m1(c["m1"], k["m1"]) for c, k in zip(cfg_runs, ctrl_runs)]
    return {"noninferior": ok, "ci_acc": [lo, hi], "med_dm2": float(np.median(d_m2)),
            "m1_wins": int(sum(x == 1 for x in cmp)), "m1_losses": int(sum(x == -1 for x in cmp))}


def choose(cfgs, sums):
    """Aturan pilih SPEC 5.3. cfgs[i] = (V, gamma, n_min). Kembali: (indeks, alasan)."""
    simpler = lambda i: (cfgs[i][1], cfgs[i][0], cfgs[i][2])      # gamma, V, n_min lebih kecil
    feas = [i for i in range(len(cfgs)) if sums[i]["noninferior"]]
    if not feas:
        i = min(range(len(cfgs)), key=lambda i: (-sums[i]["ci_acc"][0], *simpler(i)))
        return i, "tidak ada konfigurasi non-inferior: batas bawah CI terbesar (hasil negatif)"
    best = max(sums[i]["med_dm2"] for i in feas)
    cand = [i for i in feas if sums[i]["med_dm2"] >= best - TIE_M2 - 1e-12]
    i = min(cand, key=lambda i: (-sums[i]["m1_wins"], *simpler(i)))
    return i, f"non-inferior; {len(cand)} kandidat dalam {TIE_M2} dari median dM2 terbaik"


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def main():
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    head = git("rev-parse", "HEAD")
    t_all = time.perf_counter()
    env = load_env()
    cfgs = grid()
    ctrl, per_cfg = [], [[] for _ in cfgs]
    run_hash = {"control": [], "configs": [[] for _ in cfgs]}
    for seed in SEEDS:
        ctx = seed_context(env, seed)
        m, r = run_one(env, ctx, bl.FixedWeightHeartbeat(), 1)
        ctrl.append(m)
        run_hash["control"].append(r["hash"][:16])
        for j, (V, g, n) in enumerate(cfgs):
            sel = bl.FRESCO(env["traces"], env["eb"], env["ab"], V=V, gamma=g)
            m, r = run_one(env, ctx, sel, n)
            per_cfg[j].append(m)
            run_hash["configs"][j].append(r["hash"][:16])
        print(f"seed {seed} selesai  {time.perf_counter() - t_all:7.1f} s")

    sums = [summarize(per_cfg[j], ctrl, j) for j in range(len(cfgs))]
    i, why = choose(cfgs, sums)
    V, g, n = cfgs[i]
    print(f"TERPILIH: V={V} gamma={g} n_min={n}  ({why})")
    print(f"  {sums[i]}")
    if g == 0.0:
        print("  gamma = 0 -> aturan 9.14 berlaku (EWMA latensi dicoret dari kontribusi)")

    res = {"git_head": head, "python": platform.python_version(), "numpy": np.__version__,
           "seeds": SEEDS, "rho": RHO, "delta": DELTA, "tie_m2": TIE_M2,
           "grid": [list(c) for c in cfgs], "summaries": sums,
           "chosen": {"index": i, "V": V, "gamma": g, "n_min": n, "reason": why},
           "control": ctrl, "configs": per_cfg, "run_hash16": run_hash,
           "total_runtime_s": round(time.perf_counter() - t_all, 1)}
    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"selesai {res['total_runtime_s']} s; sha256 {OUT} "
          f"{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()