"""analisis_r24.py - SPEC 9.38(b2): analisis empat kondisi R2.4 (sens_val_r24_*.json).
Keluarga 1: E-FRESCO vs 8 pembanding utama, lewat analisis_sensitivitas.judge_block (sama dengan 9.20f/9.35).
Keluarga 2 (Holm tersendiri): E-FRESCO vs oldest_energy, wics, eacs_fl, lewat analisis.evaluate (sama dengan 9.37).
Ditambah ringkasan deskriptif seperti analisis_r22. Keluaran: analisis_r24.json. Tidak menjalankan run."""
import hashlib
import json
import os

import numpy as np

import analisis as an
import analisis_sensitivitas as asv
import konfirmasi as kf
from konfirmasi import UTAMA

KONF_VAL = ("konfirmasi_val.json", "3c1cb1d5acff1779")
OUT = "analisis_r24.json"
NEW = ["oldest_energy", "wics", "eacs_fl"]
SHA = {"r24_pion_tinggi": "b7ac24b1d6737666", "r24_hb_0.8": "0680b6445a1ee525",
       "r24_k4": "faeb2e35bf34f7b9", "r24_campuran": "eb982722315173dc"}


def sha16(path):
    return asv.sha16_lf(open(path, "rb").read())


def deskriptif(data, m):
    R, C = data["runs"][m], data["seeds_ctx"]
    ms = an.method_metrics(data, m, 0.95, True, 1.0)
    d = an.describe(ms, R)
    over = float(np.median([r["metrics"]["energy_total"] / c["budget"] - 1 for r, c in zip(R, C)]))
    return {"acc_final_median": d["acc_final"]["median"], "energy_total_median": d["energy_total"]["median"],
            "overshoot_median": over, "jain_median": d["jain"]["median"], "reached_frac": d["m1_reached_frac"]}


def main():
    if kf.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada (tidak ditimpa).")
    K = asv.load(*KONF_VAL)
    res = {"spec": "9.38b2", "git_head": kf.git("rev-parse", "HEAD"), "input_sha16": {KONF_VAL[0]: KONF_VAL[1]},
           "kondisi": {}}
    for f, s in SHA.items():
        p = f"sens_val_{f}.json"
        h = sha16(p)
        if h != s:
            raise SystemExit(f"BERHENTI: sha {p} {h} != {s}")
        S = asv.load(p, h)
        res["input_sha16"][p] = h
        miss = [m for m in ["fresco", *UTAMA, *NEW] if m not in S["runs"]]
        if miss:
            raise SystemExit(f"BERHENTI: {p} tidak memuat {miss}")
        k1 = asv.judge_block(asv.merge(K, S), UTAMA)
        data = {"runs": S["runs"], "seeds_ctx": S["seeds_ctx"], "config": K["config"]}
        an.check_consistency(data)
        comps, jud, _ = an.evaluate(data, *an.SETTINGS["utama"], NEW)
        desc = {m: deskriptif(data, m) for m in ["fresco", *UTAMA, *NEW]}
        res["kondisi"][f] = {"params": S["params"], "keluarga_utama": k1,
                             "fresco_budget": asv.fresco_budget(asv.merge(K, S)),
                             "keluarga_937": {"comparisons": comps, "judgement": jud}, "deskriptif": desc}

    print("KELUARGA UTAMA (8 pembanding, aturan 9.18):")
    for f, b in res["kondisi"].items():
        k1, fb = b["keluarga_utama"], b["fresco_budget"]
        print(f"  {f:16s} unggul {k1['unggul_n']}/{k1['family_size']}  FRESCO r med {100 * fb['r_median']:+.1f}%  "
              f"acc akhir {fb['acc_final_median']:.4f}  tidak unggul atas: {', '.join(k1['tidak_unggul']) or '-'}")
    print("\nKELUARGA 9.37 (Holm tersendiri):  (a) (b) kalah UNGGUL  dAcc rerata [CI90]  M1 m/k pHolm  pHolm M2")
    for f, b in res["kondisi"].items():
        for x in NEW:
            c, j = b["keluarga_937"]["comparisons"][x], b["keluarga_937"]["judgement"][x]
            print(f"  {f:16s} {x:14s} {'Y' if j['a'] else 'T'}   {'Y' if j['b'] else 'T'}  {j['n_worse']:3d}   "
                  f"{'YA' if j['unggul'] else 'tidak':5s} {100 * c['acc']['mean']:+5.2f} "
                  f"[{100 * c['acc']['ci90'][0]:+5.2f};{100 * c['acc']['ci90'][1]:+5.2f}]  "
                  f"{c['m1']['wins']:2d}/{c['m1']['losses']:2d} {j['p_holm']['m1']:6.3f}  {j['p_holm']['m2']:6.3f}")
    print("\nDESKRIPTIF (median 30 seed): acc akhir | E total J | lewat anggaran | Jain | capai target")
    for f, b in res["kondisi"].items():
        print(f"  {f}")
        for m, d in b["deskriptif"].items():
            print(f"    {m:18s} {d['acc_final_median']:.4f} | {d['energy_total_median']:6.3f} | "
                  f"{100 * d['overshoot_median']:+6.1f}% | {d['jain_median']:.3f} | {100 * d['reached_frac']:5.1f}%")
    text = json.dumps(res, ensure_ascii=False, indent=1, default=kf._np)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"sha256 {OUT} {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
