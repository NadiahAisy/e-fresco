"""tune_eacs_val.py - SPEC 9.37: penyetelan V EACS-FL pada seed dev 43-62 dengan prosedur dan data
validasi yang sama dengan 9.33 (tune_dev_val.load_env/seed_context/run_one, tune_dev.summarize/choose,
acuan fixed_weight_cs_hb). Keluaran tune_eacs_val.json."""
import hashlib
import json
import os
import time

import numpy as np

import baselines as bl
import baselines_r22 as b2
import tune_dev as td
import tune_dev_val as tv

GRID_V = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
OUT = "tune_eacs_val.json"


def main():
    if td.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada (tidak ditimpa).")
    head, t0 = td.git("rev-parse", "HEAD"), time.perf_counter()
    env = tv.load_env()
    cfgs = [(V, 0.0, 1) for V in GRID_V]           # bentuk (V, gamma, n_min) agar td.choose dipakai apa adanya
    ctrl, per = [], [[] for _ in cfgs]
    for seed in td.SEEDS:
        ctx = tv.seed_context(env, seed)
        m, _ = tv.run_one(env, ctx, bl.FixedWeightHeartbeat(), 1)
        ctrl.append(m)
        for j, (V, _g, _n) in enumerate(cfgs):
            m, _ = tv.run_one(env, ctx, b2.EACSFL(env["eb"], V=V), 1)
            per[j].append(m)
        print(f"seed {seed} selesai {time.perf_counter() - t0:7.1f} s")
    sums = [td.summarize(per[j], ctrl, j) for j in range(len(cfgs))]
    i, why = td.choose(cfgs, sums)
    for j, (V, _g, _n) in enumerate(cfgs):
        print(f"  V={V:<5} {sums[j]}")
    print(f"TERPILIH EACS-FL: V={cfgs[i][0]}  ({why})")
    res = {"spec": "9.37", "git_head": head, "grid_V": GRID_V, "summaries": sums,
           "chosen": {"index": i, "V": cfgs[i][0], "reason": why}, "control": ctrl, "configs": per,
           "total_runtime_s": round(time.perf_counter() - t0, 1)}
    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"sha256 {OUT} {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
