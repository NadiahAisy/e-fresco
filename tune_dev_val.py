"""tune_dev_val.py - SPEC 9.33: penyetelan ulang V, gamma, n_min pada seed dev 43-62 dengan
akurasi diukur pada DATA VALIDASI (fl.resident_eval_rows 21 subjek latih); test resmi tidak dibaca.
Grid, kontrol (fixed_weight_cs_hb), rho, delta, TIE_M2, summarize dan aturan pilih diambil dari
tune_dev.py (5.3) TANPA perubahan. Tau per seed = rho x akurasi acuan validasi (acuan_dev_val.json).
Keluaran: tune_dev_val.json. Menolak jalan bila berkas terlacak belum di-commit atau keluaran ada."""
import hashlib
import json
import os
import platform
import time

import numpy as np

import acuan as ac
import baselines as bl
import fl_loop as fl
import metrik as mt
import tune_dev as td
from inputs import load_inputs
from model import SoftmaxLinear
from schedule import build_schedule, load_latency_traces, merged_config

ACUAN = "acuan_dev_val.json"
OUT = "tune_dev_val.json"
LAMA = {"V": 3.0, "gamma": 0.0, "n_min": 1}      # 9.16


def load_env():
    y, subj, cal = load_inputs(td.DATA, td.CALIB)
    X_tr, _x_te, _y_te = fl.load_arrays(td.DATA, y, subj)
    del _x_te, _y_te                       # test resmi tidak dipakai (9.33)
    traces = load_latency_traces(cal, merged_config())
    eb, ab = bl.load_fresco_params()
    with open(ACUAN, encoding="utf-8") as f:
        acu = {int(r["seed"]): float(r["eval_e_star_val"]["accuracy"]) for r in json.load(f)["runs"]}
    return {"y": np.asarray(y, dtype=np.int64), "subj": subj, "cal": cal, "traces": traces,
            "X_tr": X_tr, "eb": float(eb), "ab": float(ab), "acuan": acu}


def seed_context(env, seed):
    sc = build_schedule(env["y"], env["subj"], env["traces"], seed, {})
    rows = np.concatenate(fl.resident_eval_rows(sc, env["subj"])).astype(np.int64)
    Xv, yv = env["X_tr"][rows], env["y"][rows]
    acc0 = ac.evaluate_params(SoftmaxLinear(seed=seed).get_parameters(), Xv, yv,
                              env["X_tr"], env["y"], sc, env["subj"])["accuracy"]
    return {"seed": seed, "sc": sc, "Xv": Xv, "yv": yv, "acc0": float(acc0),
            "tau": td.RHO * env["acuan"][seed], "budget": int(sc.T) * env["eb"],
            "N": len(sc.release_rows), "n_val": int(rows.size),
            "val_rows_sha16": hashlib.sha256(rows.tobytes()).hexdigest()[:16]}


def run_one(env, ctx, selector, n_floor):
    r = fl.run_federation(selector, ctx["sc"], env["cal"], env["traces"], env["X_tr"], env["y"],
                          env["subj"], ctx["Xv"], ctx["yv"], seed=ctx["seed"],
                          num_rounds=None, n_floor=int(n_floor))
    return mt.run_metrics(r, ctx["acc0"], ctx["tau"], ctx["budget"], ctx["N"]), r


def main():
    if td.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada (tidak ditimpa).")
    head = td.git("rev-parse", "HEAD")
    t_all = time.perf_counter()
    env = load_env()
    cfgs = td.grid()
    ctrl, per_cfg, val_info = [], [[] for _ in cfgs], []
    run_hash = {"control": [], "configs": [[] for _ in cfgs]}
    for seed in td.SEEDS:
        ctx = seed_context(env, seed)
        val_info.append({"seed": seed, "n_val": ctx["n_val"], "val_rows_sha16": ctx["val_rows_sha16"],
                         "tau": ctx["tau"], "acc0": ctx["acc0"]})
        m, r = run_one(env, ctx, bl.FixedWeightHeartbeat(), 1)
        ctrl.append(m)
        run_hash["control"].append(r["hash"][:16])
        for j, (V, g, n) in enumerate(cfgs):
            sel = bl.FRESCO(env["traces"], env["eb"], env["ab"], V=V, gamma=g)
            m, r = run_one(env, ctx, sel, n)
            per_cfg[j].append(m)
            run_hash["configs"][j].append(r["hash"][:16])
        print(f"seed {seed} selesai  {time.perf_counter() - t_all:7.1f} s")

    sums = [td.summarize(per_cfg[j], ctrl, j) for j in range(len(cfgs))]
    i, why = td.choose(cfgs, sums)
    V, g, n = cfgs[i]
    sama = (V == LAMA["V"] and g == LAMA["gamma"] and n == LAMA["n_min"])
    print(f"TERPILIH (9.33): V={V} gamma={g} n_min={n}  ({why})")
    print(f"  {sums[i]}")
    print("  SAMA dengan 9.16 -> aturan 9.33 (i)" if sama else
          "  BERBEDA dari 9.16 -> aturan 9.33 (ii): konfirmasi dijalankan ulang")

    res = {"spec": "9.33", "git_head": head, "python": platform.python_version(),
           "numpy": np.__version__, "seeds": td.SEEDS, "rho": td.RHO, "delta": td.DELTA,
           "tie_m2": td.TIE_M2, "grid": [list(c) for c in cfgs], "summaries": sums,
           "chosen": {"index": i, "V": V, "gamma": g, "n_min": n, "reason": why},
           "sama_dengan_9_16": sama, "validation": val_info,
           "control": ctrl, "configs": per_cfg, "run_hash16": run_hash,
           "total_runtime_s": round(time.perf_counter() - t_all, 1)}
    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"selesai {res['total_runtime_s']} s; sha256 {OUT} "
          f"{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
