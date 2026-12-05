"""kurva_r25b.py - SPEC 9.39(a), R2.5, versi koreksi dari kurva_r25.py: definisi disamakan PERSIS dengan
metrik.py (SPEC 5.2). Akurasi saat berhenti pada energi f = m2(acc~, energi, f*B, acc0), dengan acc~ rerata
3 ronde (smooth3); pada f = 1 nilainya sama dengan M2. Capai target pada f = M1 tercapai dan energi M1 <= f*B;
pada f tak hingga sama dengan m1 reached. kurva_r25.py memakai akurasi mentah dan "ada satu ronde >= tau",
sehingga tidak cocok dengan M1; hasilnya tidak dipakai. Deskriptif saja.
Keluaran: kurva_r25b.json dan Gambar_r25b_kurva.png."""
import hashlib
import json
import os
import subprocess

import numpy as np

import metrik as mt

KVAL, KVAL_SHA = "konfirmasi_val.json", "3c1cb1d5acff1779"
KR22 = "konfirmasi_r22.json"
OUT, FIG = "kurva_r25b.json", "Gambar_r25b_kurva.png"
BOOT_KEY = 9391
F = np.round(np.arange(0.1, 2.0001, 0.1), 2)
TABEL_F = [0.25, 0.5, 0.75, 1.0]
UTAMA = ["random_selection", "energy_only_cs", "latency_only_cs", "fixed_weight_cs", "adaptive_weight",
         "rpow_d10", "oort", "yang_aou"]
METODE = ["fresco", *UTAMA, "fresco_tanpa_Z", "fresco_Z_frek", "oldest_energy", "wics", "eacs_fl", "no_selection"]
NAMA = {"fresco": "E-FRESCO", "random_selection": "Random", "energy_only_cs": "Energy-only",
        "latency_only_cs": "Latency-only", "fixed_weight_cs": "Fixed-weight", "adaptive_weight": "Adaptive-weight",
        "rpow_d10": "Power-of-Choice", "oort": "Oort", "yang_aou": "Age-based", "fresco_tanpa_Z": "No waiting queue",
        "fresco_Z_frek": "Frequency queue", "oldest_energy": "Oldest-eligible", "wics": "WICS", "eacs_fl": "EACS-FL",
        "no_selection": "All clients"}


def sha16(p):
    return hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def ci_median(v, key):
    v = np.asarray(v, dtype=float)
    rng = np.random.default_rng([BOOT_KEY, key])
    b = np.median(v[rng.integers(0, v.size, size=(10000, v.size))], axis=1)
    return {"median": float(np.median(v)), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


def kurva(rec, ctx):
    acc_s = mt.smooth3(np.asarray(rec["acc"], dtype=float))
    energy = np.cumsum(np.asarray(rec["round_energy"], dtype=float))
    B, tau, a0 = ctx["budget"], ctx["tau"], ctx["acc0"]
    hit = mt.m1(acc_s, energy, tau)
    out_acc = [mt.m2(acc_s, energy, f * B, a0)["acc"] for f in F]
    out_hit = [bool(hit["reached"] and hit["energy"] <= f * B) for f in F]
    return out_acc, out_hit, bool(hit["reached"])


def main():
    if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip():
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada.")
    if sha16(KVAL) != KVAL_SHA:
        raise SystemExit(f"BERHENTI: sha {KVAL} berubah")
    K, R = json.load(open(KVAL, encoding="utf-8")), json.load(open(KR22, encoding="utf-8"))
    ctxs = K["seeds_ctx"]
    if [c["seed"] for c in R["seeds_ctx"]] != [c["seed"] for c in ctxs]:
        raise SystemExit("BERHENTI: seed r22 tidak sejajar")
    runs = {m: (K["runs"][m] if m in K["runs"] else R["runs"][m]) for m in METODE}
    A, H = {}, {}
    print("cek definisi vs metrik.py (harus sama persis):")
    for m in METODE:
        rows = [kurva(r, c) for r, c in zip(runs[m], ctxs)]
        A[m] = np.array([x[0] for x in rows])
        H[m] = np.array([x[1] for x in rows])
        n_def = sum(x[2] for x in rows)
        n_m1 = sum(bool(r["metrics"]["m1"]["reached"]) for r in runs[m])
        i1 = int(np.argmin(np.abs(F - 1.0)))
        m2_beda = sum(abs(x[0][i1] - r["metrics"]["m2"]["acc"]) > 1e-12 for x, r in zip(rows, runs[m]))
        print(f"  {m:18s} capai {n_def:2d}/30 vs m1 {n_m1:2d}/30;  akurasi f=1 beda dari M2: {m2_beda} seed"
              + ("" if n_def == n_m1 and m2_beda == 0 else "  <- BEDA"))
        if n_def != n_m1 or m2_beda:
            raise SystemExit("BERHENTI: definisi tidak sama dengan metrik.py")
    res = {"spec": "9.39a (koreksi definisi = metrik.py)", "f": F.tolist(), "input_sha16": {KVAL: KVAL_SHA, KR22: sha16(KR22)}, "metode": {}}
    for j, m in enumerate(METODE):
        d = {"acc": [ci_median(A[m][:, i], 100 * j + i) for i in range(len(F))],
             "frac_reached": H[m].mean(axis=0).tolist()}
        if m != "fresco":
            d["diff_fresco_minus"] = [ci_median(A["fresco"][:, i] - A[m][:, i], 5000 + 100 * j + i) for i in range(len(F))]
        res["metode"][m] = d
    idx = {f: int(np.argmin(np.abs(F - f))) for f in TABEL_F}
    print("\nAKURASI SAAT BERHENTI PADA ENERGI f x ANGGARAN (median [CI95]) | porsi capai target")
    print(f"{'metode':18s}" + "".join(f"{'f=' + str(f):>26s}" for f in TABEL_F))
    for m in METODE:
        d = res["metode"][m]
        print(f"{m:18s}" + "".join(f"  {100 * d['acc'][idx[f]]['median']:5.1f} [{100 * d['acc'][idx[f]]['ci95'][0]:4.1f},"
                                   f"{100 * d['acc'][idx[f]]['ci95'][1]:4.1f}] {100 * d['frac_reached'][idx[f]]:3.0f}%" for f in TABEL_F))
    print("\nSELISIH E-FRESCO MINUS METODE (pp; median selisih berpasangan [CI95])")
    for m in METODE[1:]:
        d = res["metode"][m]["diff_fresco_minus"]
        print(f"{m:18s}" + "".join(f"  {100 * d[idx[f]]['median']:+5.1f} [{100 * d[idx[f]]['ci95'][0]:+5.1f},{100 * d[idx[f]]['ci95'][1]:+5.1f}]"
                                   for f in TABEL_F))
    print("\nPERINGKAT MEDIAN E-FRESCO (1 = tertinggi) di antara metode selain 'All clients':")
    peer = [m for m in METODE if m != "no_selection"]
    rank = {}
    for f in TABEL_F:
        med = {m: res["metode"][m]["acc"][idx[f]]["median"] for m in peer}
        rank[f] = 1 + sum(v > med["fresco"] for m, v in med.items() if m != "fresco")
        print(f"  f={f}: {rank[f]} dari {len(peer)}")
    res["rank_fresco"] = {str(k): v for k, v in rank.items()}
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
    pilih = [("fresco", "k", "-"), ("wics", "#1f77b4", "--"), ("eacs_fl", "#2ca02c", "-."),
             ("oldest_energy", "#9467bd", ":"), ("random_selection", "#7f7f7f", "--"), ("oort", "#ff7f0e", "-."),
             ("yang_aou", "#8c564b", ":"), ("fresco_tanpa_Z", "#d62728", "--")]
    fig, ax = plt.subplots(1, 2, figsize=(17 / 2.54, 6.5 / 2.54))
    for m, c, ls in pilih:
        d = res["metode"][m]
        med = [100 * x["median"] for x in d["acc"]]
        lo = [100 * x["ci95"][0] for x in d["acc"]]
        hi = [100 * x["ci95"][1] for x in d["acc"]]
        ax[0].plot(F, med, color=c, ls=ls, lw=1.2 if m == "fresco" else 0.9, label=NAMA[m])
        ax[0].fill_between(F, lo, hi, color=c, alpha=0.12, lw=0)
        ax[1].plot(F, [100 * v for v in d["frac_reached"]], color=c, ls=ls, lw=1.2 if m == "fresco" else 0.9)
    ax[0].set(xlabel="Energy spent / budget", ylabel="Smoothed accuracy (%)", title="(a) Accuracy when stopped")
    ax[1].set(xlabel="Energy spent / budget", ylabel="Runs reaching target (%)", title="(b) Target reached")
    for a in ax:
        a.axvline(1.0, color="0.6", lw=0.6)
        a.grid(alpha=0.3, lw=0.4)
    ax[0].legend(fontsize=6.5, ncol=1, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG, dpi=300)
    print(f"gambar {FIG}")


if __name__ == "__main__":
    main()
