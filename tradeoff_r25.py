"""tradeoff_r25.py - SPEC 9.39(b), R2.5: trade-off anggaran vs waktu tunggu untuk E-FRESCO dan dua ablasi
antrean, pada anggaran 0,6x / 0,8x (utama) / 1,0x, serta E-FRESCO pada target tunggu 1,2x / 2,0x.
Metrik tunggu memakai waktu_tunggu.run_metrics (definisi 9.38a, a_bar terkunci). Baca-saja kecuali
menulis tradeoff_r25.json dan Gambar_r25_tradeoff.png."""
import gzip
import hashlib
import json
import os
import subprocess

import numpy as np

import baselines as bl
import waktu_tunggu as wt
from inputs import load_inputs
from schedule import build_schedule, load_latency_traces, merged_config

OUT, FIG = "tradeoff_r25.json", "Gambar_r25_tradeoff.png"
SEEDS = list(range(2000, 2030))
R = "sensitivitas_val_raw"
TITIK = [  # (label, metode, berkas ringkas, folder raw, sha terkunci atau None)
    ("E0.6", "fresco", "sens_val_c2_E0.6.json", os.path.join(R, "c2_E0.6"), None),
    ("E0.6", "fresco_tanpa_Z", "sens_val_r25_E0.6_abl.json", os.path.join(R, "r25_E0.6_abl"), "d4be0d873195dd02"),
    ("E0.6", "fresco_Z_frek", "sens_val_r25_E0.6_abl.json", os.path.join(R, "r25_E0.6_abl"), "d4be0d873195dd02"),
    ("E0.8", "fresco", "konfirmasi_val.json", "konfirmasi_val_raw", "3c1cb1d5acff1779"),
    ("E0.8", "fresco_tanpa_Z", "konfirmasi_val.json", "konfirmasi_val_raw", "3c1cb1d5acff1779"),
    ("E0.8", "fresco_Z_frek", "konfirmasi_val.json", "konfirmasi_val_raw", "3c1cb1d5acff1779"),
    ("E1.0", "fresco", "sens_val_c2_E1.0.json", os.path.join(R, "c2_E1.0"), None),
    ("E1.0", "fresco_tanpa_Z", "sens_val_r25_E1.0_abl.json", os.path.join(R, "r25_E1.0_abl"), "e107ccb395a42852"),
    ("E1.0", "fresco_Z_frek", "sens_val_r25_E1.0_abl.json", os.path.join(R, "r25_E1.0_abl"), "e107ccb395a42852"),
    ("A1.2", "fresco", "sens_val_c1_A1.2.json", os.path.join(R, "c1_A1.2"), None),
    ("A2.0", "fresco", "sens_val_c1_A2.0.json", os.path.join(R, "c1_A2.0"), None),
]
NAMA = {"fresco": "E-FRESCO", "fresco_tanpa_Z": "No waiting queue", "fresco_Z_frek": "Frequency queue"}


def sha16(p):
    return hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def main():
    if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip():
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada.")
    _eb, a_bar = bl.load_fresco_params()
    y, subj, cal = load_inputs(r"data\UCI HAR Dataset", "calibration.json")
    traces = load_latency_traces(cal, merged_config())
    cls = {s: build_schedule(y, subj, traces, s, {}).device_class for s in SEEDS}
    res = {"spec": "9.39b", "a_bar": a_bar, "input_sha16": {}, "titik": []}
    cache = {}
    for j, (lab, m, ring, raw, sha) in enumerate(TITIK):
        h = sha16(ring)
        if sha and h != sha:
            raise SystemExit(f"BERHENTI: sha {ring} {h} != {sha}")
        res["input_sha16"][ring] = h
        J = cache.setdefault(ring, json.load(open(ring, encoding="utf-8")))
        rows = []
        for rec, ctx in zip(J["runs"][m], J["seeds_ctx"]):
            if rec["seed"] != ctx["seed"]:
                raise SystemExit("BERHENTI: seed tidak sejajar")
            r = json.loads(gzip.decompress(open(os.path.join(raw, f"{m}__{rec['seed']}.json.gz"), "rb").read()))
            r = r.get("run", r)
            if r["hash"] != rec["hash"]:
                raise SystemExit(f"BERHENTI: hash {lab} {m} {rec['seed']}")
            w = wt.run_metrics(r["rounds"], cls[rec["seed"]], a_bar)
            rows.append({"over": rec["metrics"]["energy_total"] / ctx["budget"] - 1, "acc": rec["acc"][-1],
                         "reached": bool(rec["metrics"]["m1"]["reached"]), "max_elig": w["max_eligible_wait"],
                         "p90": w["w_sel_p90"], "frac_over": w["frac_clientround_over"]})
        s = {k: wt.ci_median([x[k] for x in rows], 900 + 10 * j + i)
             for i, k in enumerate(["over", "acc", "max_elig", "p90", "frac_over"])}
        s["reached_frac"] = float(np.mean([x["reached"] for x in rows]))
        res["titik"].append({"label": lab, "metode": m, "ringkas": s})
    print(f"a_bar terkunci {a_bar:.3f}; median [CI95] atas 30 seed")
    print(f"{'titik':5s} {'metode':16s} {'lewat anggaran %':>20s} {'acc akhir %':>20s} {'tunggu eligible maks':>22s} "
          f"{'p90 tunggu':>12s} {'%clientronde>a_bar':>22s} capai")
    for t in res["titik"]:
        s = t["ringkas"]
        f = lambda k, sc=1: f"{sc * s[k]['median']:6.1f} [{sc * s[k]['ci95'][0]:5.1f},{sc * s[k]['ci95'][1]:5.1f}]"
        print(f"{t['label']:5s} {t['metode']:16s} {f('over', 100):>20s} {f('acc', 100):>20s} {f('max_elig'):>22s} "
              f"{s['p90']['median']:12.1f} {f('frac_over', 100):>22s} {100 * s['reached_frac']:4.0f}%")
    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"sha256 {OUT} {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")
    gambar(res)


def gambar(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 8})
    gaya = {"fresco": ("k", "o", "-"), "fresco_tanpa_Z": ("#d62728", "s", "--"), "fresco_Z_frek": ("#1f77b4", "^", "-.")}
    fig, ax = plt.subplots(1, 2, figsize=(17 / 2.54, 6.5 / 2.54))
    for m, (c, mk, ls) in gaya.items():
        pts = [t for t in res["titik"] if t["metode"] == m and t["label"].startswith("E")]
        x = [float(t["label"][1:]) for t in pts]
        for k, a in (("max_elig", ax[0]), ("frac_over", ax[1])):
            sc = 100 if k == "frac_over" else 1
            yv = [sc * t["ringkas"][k]["median"] for t in pts]
            lo = [sc * (t["ringkas"][k]["median"] - t["ringkas"][k]["ci95"][0]) for t in pts]
            hi = [sc * (t["ringkas"][k]["ci95"][1] - t["ringkas"][k]["median"]) for t in pts]
            a.errorbar(x, yv, yerr=[lo, hi], color=c, marker=mk, ls=ls, lw=0.9, ms=4, capsize=2, label=NAMA[m])
    ax[0].set(xlabel="Energy allowance factor", ylabel="Longest eligible wait (rounds)", title="(a) Longest wait")
    ax[1].set(xlabel="Energy allowance factor", ylabel="Eligible client-rounds above target (%)", title="(b) Waits above target")
    for a in ax:
        a.grid(alpha=0.3, lw=0.4)
    ax[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG, dpi=300)
    print(f"gambar {FIG}")


if __name__ == "__main__":
    main()
