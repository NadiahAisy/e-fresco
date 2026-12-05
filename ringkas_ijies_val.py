"""ringkas_ijies_val.py - SPEC 9.34 (deskriptif): angka ringkas yang SAMA dengan ringkas_ijies.py,
dihitung dari konfirmasi_val.json. Di akhir dicetak berdampingan dengan ringkas_ijies.json (9.16)."""
import hashlib
import json
import os

import numpy as np

from konfirmasi import UTAMA

IN, SHA16 = "konfirmasi_val.json", "3c1cb1d5acff1779"
OUT, OLD = "ringkas_ijies_val.json", "ringkas_ijies.json"


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada (tidak ditimpa).")
    raw = open(IN, "rb").read()
    sha = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()[:16]
    if sha != SHA16:
        raise SystemExit(f"BERHENTI: sha256 {IN} {sha} != {SHA16}")
    d = json.loads(raw)
    F = d["runs"]["fresco"]
    m = lambda r, k: r["metrics"][k]
    rows = {}
    for x in UTAMA:
        X = d["runs"][x]
        pairs = list(zip(F, X))
        both = [(m(f, "m1")["energy"], m(g, "m1")["energy"]) for f, g in pairs
                if m(f, "m1")["reached"] and m(g, "m1")["reached"]]
        red = np.array([100 * (ex - ef) / ex for ef, ex in both])
        etot = np.array([100 * (m(g, "energy_total") - m(f, "energy_total")) / m(g, "energy_total")
                         for f, g in pairs])
        pp = lambda k, sub=None: np.array([100 * ((m(f, k)[sub] if sub else m(f, k)) -
                                                  (m(g, k)[sub] if sub else m(g, k)))
                                           for f, g in pairs], dtype=float)
        worst = pp("worst_resident")
        rows[x] = {
            "m1_both_reached": len(both),
            "m1_only_fresco": int(sum(m(f, "m1")["reached"] and not m(g, "m1")["reached"] for f, g in pairs)),
            "m1_only_other": int(sum(m(g, "m1")["reached"] and not m(f, "m1")["reached"] for f, g in pairs)),
            "m1_energy_saving_pct_median": float(np.median(red)) if red.size else None,
            "m1_energy_saving_pct_mean": float(np.mean(red)) if red.size else None,
            "energy_total_saving_pct_median": float(np.median(etot)),
            "m2_pp_mean": float(np.mean(pp("m2", "acc"))),
            "acc_final_pp_mean": float(np.mean(pp("acc_final"))),
            "macro_f1_pp_mean": float(np.mean(pp("macro_f1_final"))),
            "worst_pp_mean": float(np.mean(worst[np.isfinite(worst)])),
        }
    fa = {"acc_final_median": float(np.median([m(r, "acc_final") for r in F])),
          "m1_reached_frac": float(np.mean([m(r, "m1")["reached"] for r in F])),
          "energy_total_median_J": float(np.median([m(r, "energy_total") for r in F]))}

    print("PASCA-HASIL deskriptif 9.34 (konfirmasi_val 2000-2029, V=0.3). Positif = FRESCO lebih baik.")
    print(f"{'pembanding':20s} {'hemat E->target %':>18s} {'hemat E total %':>16s} {'M2 pp':>7s}"
          f" {'akurasi pp':>10s} {'mF1 pp':>7s} {'terburuk pp':>11s}  capai(keduanya/F saja/X saja)")
    for x, r in rows.items():
        s = r["m1_energy_saving_pct_median"]
        print(f"{x:20s} {('-' if s is None else f'{s:+.1f}'):>18s} {r['energy_total_saving_pct_median']:+16.1f}"
              f" {r['m2_pp_mean']:+7.2f} {r['acc_final_pp_mean']:+10.2f} {r['macro_f1_pp_mean']:+7.2f}"
              f" {r['worst_pp_mean']:+11.2f}  {r['m1_both_reached']}/{r['m1_only_fresco']}/{r['m1_only_other']}")
    print("FRESCO absolut:", json.dumps(fa))

    if os.path.exists(OLD):
        o = json.load(open(OLD, encoding="utf-8"))
        print("\nBERDAMPINGAN  lama = 9.16 (V=3)  |  baru = 9.34 (V=0.3)")
        print(f"{'pembanding':20s} {'hemat E->target % lama/baru':>28s} {'M2 pp lama/baru':>18s} {'akurasi pp lama/baru':>22s}")
        f1 = lambda v: "-" if v is None else f"{v:+.1f}"
        for x in UTAMA:
            a, b = o["rows"][x], rows[x]
            print(f"{x:20s} {f1(a['m1_energy_saving_pct_median']):>13s} / {f1(b['m1_energy_saving_pct_median']):<12s}"
                  f" {a['m2_pp_mean']:+7.2f} / {b['m2_pp_mean']:+7.2f}"
                  f" {a['acc_final_pp_mean']:+9.2f} / {b['acc_final_pp_mean']:+7.2f}")
        print("FRESCO absolut lama:", json.dumps(o["fresco"]))

    res = {"label": "PASCA-HASIL deskriptif 9.34 dari konfirmasi_val.json",
           "input_sha16": sha, "rows": rows, "fresco": fa}
    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("sha256", OUT, hashlib.sha256(text.encode("utf-8")).hexdigest()[:16])


if __name__ == "__main__":
    main()
