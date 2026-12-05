"""param_fresco.py - SPEC 9.6/9.6a + 9.1a (C4, diagnostik): ē, Ā, E_min, E_rot dari seed dev.
Tanpa pelatihan dan tanpa akurasi. Seleksi acak direplikasi dan diverifikasi terhadap fl_loop."""
import hashlib
import json

import numpy as np

import fl_loop as fl
from cost_model import CostModel
from inputs import load_inputs
from schedule import build_schedule, load_latency_traces, merged_config

DATA, CALIB = r"data\UCI HAR Dataset", "calibration.json"
SEEDS = list(range(43, 63))
K, E_FACTOR, A_FACTOR = 5, 0.8, 1.5
OUT = "param_fresco.json"


def eligible(sc, t):
    return np.flatnonzero(sc.avail[t] & sc.report[t] & (sc.n[t] >= 1))


def random_rounds(sc, cm, seed):
    """Replika fl_loop.RandomSelection: energi teramati per ronde dan himpunan terpilih."""
    energy, sels = [], []
    for t in range(1, sc.T + 1):
        el = eligible(sc, t)
        if el.size == 0:
            energy.append(0.0)
            sels.append([])
            continue
        rng = np.random.default_rng([seed, t, fl.SELECT_STREAM])
        sel = sorted(rng.choice(el, size=min(K, el.size), replace=False).tolist())
        sels.append(sel)
        energy.append(float(cm.energy[t, sel].sum()))
    return np.array(energy), sels


def max_age_first(sc, cm, seed):
    """C4: pilih min(K, |layak|) dengan ã terbesar; belum pernah dipilih = tertua."""
    n = sc.N
    part = np.zeros(n, dtype=bool)
    a = np.zeros(n, dtype=np.int64)
    ages, energy = [], []
    for t in range(1, sc.T + 1):
        el = eligible(sc, t)
        if el.size == 0:
            energy.append(0.0)
            continue
        ages.extend(a[el[part[el]]].tolist())
        key = np.where(part[el], a[el].astype(float), np.inf)
        tie = np.random.default_rng([seed, t, fl.SELECT_STREAM]).random(el.size)
        sel = el[np.lexsort((tie, -key))[:min(K, el.size)]]
        energy.append(float(cm.energy_expected[t, sel].sum()))
        m = np.zeros(n, dtype=bool)
        m[sel] = True
        lay = np.zeros(n, dtype=bool)
        lay[el] = True
        a[lay & part & ~m] += 1
        a[m] = 1
        part[m] = True
    return float(np.mean(ages)), float(np.mean(energy))


def e_min(sc, cm):
    vals = []
    for t in range(1, sc.T + 1):
        el = eligible(sc, t)
        vals.append(float(np.sort(cm.energy_expected[t, el])[:min(K, el.size)].sum())
                    if el.size else 0.0)
    return float(np.mean(vals))


def check_against_loop(y, subj, cal, traces):
    X_tr, X_te, y_te = fl.load_arrays(DATA, y, subj)
    sc = build_schedule(y, subj, traces, 43, {})
    r = fl.run_federation(fl.RandomSelection(), sc, cal, traces, X_tr, y, subj, X_te, y_te,
                          seed=43, num_rounds=6)
    cm = CostModel(sc, cal, traces, fl.LOCAL_EPOCHS, sigma_phi=0.05)
    e, sels = random_rounds(sc, cm, 43)
    for rec in r["rounds"]:
        t = rec["t"]
        assert rec["selected"] == sels[t - 1], ("seleksi", t)
        assert rec["round_energy_j"] == e[t - 1], ("energi", t)
    print("replika random_selection == fl_loop (6 ronde, seed 43)")


def main():
    y, subj, cal = load_inputs(DATA, CALIB)
    traces = load_latency_traces(cal, merged_config())
    check_against_loop(y, subj, cal, traces)

    per_seed = []
    for seed in SEEDS:
        sc = build_schedule(y, subj, traces, seed, {})
        cm = CostModel(sc, cal, traces, fl.LOCAL_EPOCHS, sigma_phi=0.05)
        e_rand, _ = random_rounds(sc, cm, seed)
        a_mean, e_rot = max_age_first(sc, cm, seed)
        per_seed.append({"seed": seed, "sha256": sc.sha256[:16],
                         "median_energy_random_j": float(np.median(e_rand)),
                         "mean_energy_random_j": float(np.mean(e_rand)),
                         "mean_age_avail_maxage": a_mean,
                         "E_min_j": e_min(sc, cm), "E_rot_j": e_rot})
        print(f"seed {seed}: med E_rand {per_seed[-1]['median_energy_random_j']:.6g} J  "
              f"ã maxage {a_mean:.3f}  E_min {per_seed[-1]['E_min_j']:.6g}  E_rot {e_rot:.6g}")

    med = lambda k: float(np.median([p[k] for p in per_seed]))
    e_bar = E_FACTOR * med("median_energy_random_j")
    a_bar = A_FACTOR * med("mean_age_avail_maxage")
    res = {"seeds": SEEDS, "K": K, "sigma_phi": 0.05, "E_FACTOR": E_FACTOR, "A_FACTOR": A_FACTOR,
           "median_energy_random_j": med("median_energy_random_j"),
           "e_bar_j": e_bar,
           "mean_age_avail_maxage": med("mean_age_avail_maxage"),
           "A_bar": a_bar,
           "E_min_j": med("E_min_j"), "E_rot_j": med("E_rot_j"),
           "feasible_E_min_lt_e_bar": bool(med("E_min_j") < e_bar),
           "conflict_e_bar_lt_E_rot": bool(e_bar < med("E_rot_j")),
           "per_seed": per_seed}
    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(json.dumps({k: v for k, v in res.items() if k != "per_seed"}, ensure_ascii=False))
    print("sha256", OUT, hashlib.sha256(text.encode("utf-8")).hexdigest()[:16])


if __name__ == "__main__":
    main()