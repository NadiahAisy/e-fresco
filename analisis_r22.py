"""analisis_r22.py - SPEC 9.37: E-FRESCO (konfirmasi_val.json) vs tiga pembanding tambahan
(konfirmasi_r22.json) dengan aturan 9.18 yang sama (analisis.evaluate, setting utama) dan keluarga
Holm tersendiri. Juga ringkasan deskriptif dan penghematan energi seperti Tabel 5."""
import hashlib
import json
import os

import numpy as np

import analisis as an

KVAL, OUT = "konfirmasi_val.json", "analisis_r22.json"
NEW = ["oldest_energy", "wics", "eacs_fl"]


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada.")
    K = json.load(open(KVAL, encoding="utf-8"))
    R = json.load(open("konfirmasi_r22.json", encoding="utf-8"))
    if [c["seed"] for c in R["seeds_ctx"]] != [c["seed"] for c in K["seeds_ctx"]]:
        raise SystemExit("BERHENTI: seed tidak sejajar")
    data = {"runs": {"fresco": K["runs"]["fresco"], **{m: R["runs"][m] for m in NEW}},
            "seeds_ctx": K["seeds_ctx"], "config": K["config"]}
    an.check_consistency(data)
    comps, jud, dom = an.evaluate(data, *an.SETTINGS["utama"], NEW)
    F = data["runs"]["fresco"]
    rows = {}
    print(f"{'pembanding':14s} (a) (b) kalah UNGGUL  dAcc rerata [CI90]   M1 m/k pHolm  M2 rerata  pHolm  "
          f"hemat E->target med  hemat total med  capai (F/X)")
    for x in NEW:
        X = data["runs"][x]
        c, j = comps[x], jud[x]
        both = [(f["metrics"]["m1"]["energy"], g["metrics"]["m1"]["energy"]) for f, g in zip(F, X)
                if f["metrics"]["m1"]["reached"] and g["metrics"]["m1"]["reached"]]
        sav = float(np.median([100 * (ex - ef) / ex for ef, ex in both])) if both else None
        tot = float(np.median([100 * (g["metrics"]["energy_total"] - f["metrics"]["energy_total"])
                               / g["metrics"]["energy_total"] for f, g in zip(F, X)]))
        m2 = float(np.mean([100 * (f["metrics"]["m2"]["acc"] - g["metrics"]["m2"]["acc"]) for f, g in zip(F, X)]))
        rf = sum(f["metrics"]["m1"]["reached"] for f in F)
        rx = sum(g["metrics"]["m1"]["reached"] for g in X)
        rows[x] = {"saving_target_median_pct": sav, "saving_total_median_pct": tot, "m2_pp_mean": m2,
                   "reached_fresco": rf, "reached_other": rx}
        print(f"{x:14s}  {'Y' if j['a'] else 'T'}   {'Y' if j['b'] else 'T'}  {j['n_worse']:3d}   "
              f"{'YA' if j['unggul'] else 'tidak':5s}  {100 * c['acc']['mean']:+5.2f} "
              f"[{100 * c['acc']['ci90'][0]:+5.2f};{100 * c['acc']['ci90'][1]:+5.2f}]  "
              f"{c['m1']['wins']:2d}/{c['m1']['losses']:2d} {j['p_holm']['m1']:6.3f}  {m2:+6.2f}  "
              f"{j['p_holm']['m2']:6.3f}  {('-' if sav is None else f'{sav:+.1f}'):>8s}  {tot:+8.1f}   {rf}/{rx}")
    desc = {}
    for m in ["fresco"] + NEW:
        ms = an.method_metrics(data, m, 0.95, True, 1.0)
        desc[m] = an.describe(ms, data["runs"][m])
        over = np.median([r["metrics"]["energy_total"] / c["budget"] - 1 for r, c in zip(data["runs"][m], data["seeds_ctx"])])
        print(f"  {m:14s} acc akhir med {desc[m]['acc_final']['median']:.4f}  E total med "
              f"{desc[m]['energy_total']['median']:.3f} J  overshoot med {100 * over:+.1f}%  "
              f"Jain med {desc[m]['jain']['median']:.3f}  capai {100 * desc[m]['m1_reached_frac']:.1f}%")
    res = {"spec": "9.37", "comparisons": comps, "judgement": jud, "rows": rows, "descriptive": desc}
    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"sha256 {OUT} {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
