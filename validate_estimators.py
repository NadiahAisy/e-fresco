"""Tahap 3e - validasi E-hat dan L-hat terhadap ground truth pada jadwal tetap.
Mode: all = semua client tersedia ikut; rand5 = K=5 acak dari yang tersedia
(RNG kunci (seed, 9001, t), bebas metode). ell tidak divalidasi (tak ada ground truth).
"""
import json
import numpy as np
from schedule import build_schedule, load_latency_traces, merged_config, CLASS_NAMES
from cost_model import CostModel, class_params
from server_state import ServerState
from inputs import load_inputs as _load_inputs

SEEDS = range(43, 63)
SIGMAS = (0.0, 0.05, 0.10, 0.30)
MODES = ("all", "rand5")
K, EPOCHS, VAL_STREAM = 5, 10, 9001
AGE_BINS = ((1, 1, "1"), (2, 4, "2-4"), (5, 19, "5-19"), (20, 10**9, "20+"))
E_EST, L_EST = ("nominal", "ratio", "shrink", "last"), ("ewma", "last")


def run_one(sc, cal, traces, seed, sigma, mode):
    cm = CostModel(sc, cal, traces, EPOCHS, sigma_phi=sigma)
    p = class_params(cal)
    cls = [CLASS_NAMES[c] for c in sc.device_class]
    ss = ServerState([p[c]["e"] for c in cls], [p[c]["cv"] for c in cls], EPOCHS)
    R = {k: [] for k in ["cls", "age", "E_exp", "E_real", "L_true"]
         + [f"E_{e}" for e in E_EST] + [f"L_{e}" for e in L_EST]}
    dL = {e: [[] for _ in CLASS_NAMES] for e in L_EST}
    for t in range(1, sc.T + 1):
        ss.heartbeat(t, sc.report[t].astype(bool), sc.n[t])
        elig = np.flatnonzero(sc.avail[t].astype(bool))
        Eh, Lh, age = ss.energy_estimates(), ss.latency_estimates(), ss.age(t)
        for i in elig:
            if ss.k[i] == 0:
                continue
            R["cls"].append(sc.device_class[i]); R["age"].append(age[i])
            R["E_exp"].append(cm.energy_expected[t, i]); R["E_real"].append(cm.energy[t, i])
            R["L_true"].append(cm.latency_ms[t, i])
            for e in E_EST: R[f"E_{e}"].append(Eh[e][i])
            for e in L_EST: R[f"L_{e}"].append(Lh[e][i])
        if mode == "all" or len(elig) <= K:
            sel = elig
        else:
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(VAL_STREAM, t)))
            sel = np.sort(rng.choice(elig, K, replace=False))
        for i in sel:
            old = ss.latency_estimates()
            o = cm.observe(t, i)
            ss.observe(t, i, int(sc.n[t, i]), o["energy_j"], o["latency_ms"])
            new = ss.latency_estimates()
            for e in L_EST:
                if np.isfinite(old[e][i]):
                    dL[e][sc.device_class[i]].append(new[e][i] - old[e][i])
    return {k: np.asarray(v, dtype=np.float64) for k, v in R.items()}, dL


def summarize(R, dL):
    out = {}
    for c, name in enumerate(CLASS_NAMES):
        m = R["cls"] == c
        if not m.any():
            continue
        d = {"n_obs": int(m.sum())}
        for e in E_EST:
            d[f"E_{e}_rel_exp"] = float(np.mean(np.abs(R[f"E_{e}"][m] / R["E_exp"][m] - 1)))
            d[f"E_{e}_rel_real"] = float(np.mean(np.abs(R[f"E_{e}"][m] / R["E_real"][m] - 1)))
        for lo, hi, lab in AGE_BINS:
            mm = m & (R["age"] >= lo) & (R["age"] <= hi)
            for e in ("last", "shrink", "nominal"):
                d[f"E_{e}_rel_exp_age{lab}"] = (float(np.mean(np.abs(R[f"E_{e}"][mm] / R["E_exp"][mm] - 1)))
                                                if mm.any() else None)
        for e in L_EST:
            err = R[f"L_{e}"][m] - R["L_true"][m]
            d[f"L_{e}_mae"] = float(np.mean(np.abs(err)))
            d[f"L_{e}_rmse"] = float(np.sqrt(np.mean(err ** 2)))
            d[f"L_{e}_step_sd"] = float(np.std(dL[e][c], ddof=1)) if len(dL[e][c]) > 1 else None
        out[name] = d
    return out


def main():
    y, subj, cal = _load_inputs(
       r"data\UCI HAR Dataset",
       "calibration.json",
    )
    traces = load_latency_traces(cal, merged_config())
    per = {}
    for seed in SEEDS:
        sc = build_schedule(y, subj, traces, seed)
        for sg in SIGMAS:
            for md in MODES:
                per.setdefault((sg, md), []).append(summarize(*run_one(sc, cal, traces, seed, sg, md)))
    res = {}
    for (sg, md), lst in per.items():
        cell = {}
        for name in CLASS_NAMES:
            rows = [s[name] for s in lst if name in s]
            keys = rows[0].keys()
            med = {k: (float(np.median([r[k] for r in rows if r[k] is not None]))
                       if any(r[k] is not None for r in rows) else None) for k in keys}
            a = np.array([r["E_shrink_rel_exp"] for r in rows])
            med["frac_seed_shrink_lt_ratio"] = float(np.mean(a < np.array([r["E_ratio_rel_exp"] for r in rows])))
            med["frac_seed_shrink_lt_nominal"] = float(np.mean(a < np.array([r["E_nominal_rel_exp"] for r in rows])))
            med["frac_seed_ewma_lt_last_mae"] = float(np.mean(
                np.array([r["L_ewma_mae"] for r in rows]) < np.array([r["L_last_mae"] for r in rows])))
            cell[name] = med
        res[f"sigma{sg}_{md}"] = cell
    with open("validasi_estimator.json", "w") as f:
        json.dump(res, f, indent=1)
    c = res["sigma0.05_rand5"]
    print("sel utama sigma_phi=0,05 rand5 (median 20 seed); galat relatif energi vs harapan")
    for name in CLASS_NAMES:
        r = c[name]
        print(f"{name:13s} nom {r['E_nominal_rel_exp']:.3f} rat {r['E_ratio_rel_exp']:.3f} "
              f"shr {r['E_shrink_rel_exp']:.3f} last {r['E_last_rel_exp']:.3f} | "
              f"L mae ewma {r['L_ewma_mae']:.1f} last {r['L_last_mae']:.1f} ms")


if __name__ == "__main__":
    main()