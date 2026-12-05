"""buat_gambar.py - Tahap 7.5 (SPEC 9.21, 9.21a, 9.21b, 9.21c): tabel T1-T5 dan gambar F1-F8, dua bahasa.
en = paper IJIES (satu lajur 8,2 cm / dua lajur 17,2 cm, huruf 10 pt); id = buku (15 cm, 11 pt).
Ukuran berkas = ukuran cetak (tanpa bbox 'tight'), jadi gambar ditempel ke Word tanpa diubah ukurannya.
Pemakaian: py buat_gambar.py    (--ulang untuk membuat ulang; perbaikan = commit baru)"""
import gzip
import hashlib
import json
import os
import platform
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analisis as an
import konfirmasi as kf
import metrik as mt
import naskah_tabel as nt
from schedule import merged_config, night_mask

OUTDIR = "naskah_gambar"
LANGS = ("en", "id")
INPUTS = {"konfirmasi.json": "c5a73e3fb65c929e", "analisis_konfirmasi.json": "35fcbadc7273a05e",
          "ringkas_ijies.json": "019860b329a852cc", "analisis_7b.json": "cf9475cc1ec7254c",
          "analisis_sensitivitas.json": "2a83b4961445a537", "overhead_n.json": "0c928033986f4ec3",
          "diag_usia_tersedia.json": "307edd502f295cc5", "uji_ell_usia.json": "2e6a3b67787795d0"}
CM = 1 / 2.54
STYLE = {"en": {"font": 10, "w1": 8.2 * CM, "w2": 17.2 * CM, "ncol_f2": 4, "ncol_f5": 3, "h_f2": 8.5, "h_f5": 11.0},
         "id": {"font": 11, "w1": 15.0 * CM, "w2": 15.0 * CM, "ncol_f2": 3, "ncol_f5": 3, "h_f2": 9.5, "h_f5": 13.0}}
CURVE = ["fresco", "energy_only_cs", "oort", "rpow_d10", "yang_aou", "random_selection"]
# Palet solid (9.21c): merah, biru, hijau toska, oranye, abu tua, abu muda; tetap dibedakan gaya garis/penanda
RED, BLUE, GREEN, ORANGE, DGREY, LGREY = "#C8202F", "#1B91CF", "#3DAE8C", "#F28A1E", "#4D4D4D", "#A6A6A6"
COLOR = {"fresco": RED, "energy_only_cs": BLUE, "oort": GREEN, "rpow_d10": DGREY,
         "yang_aou": ORANGE, "random_selection": LGREY}
LS = {"fresco": "-", "energy_only_cs": "--", "oort": "-.", "rpow_d10": ":",
      "yang_aou": (0, (6, 2, 1, 2, 1, 2)), "random_selection": (0, (1, 1))}
SOFT = {"Q": BLUE, "Z": GREEN, "D": RED}
NIGHT = "#EDEDED"
SHORT = {"en": {"random_selection": "Random", "energy_only_cs": "Energy-only", "latency_only_cs": "Latency-only",
                "fixed_weight_cs": "Fixed-wt.", "adaptive_weight": "Adaptive-wt.",
                "rpow_d10": "rpow-d", "oort": "Oort", "yang_aou": "Yang AoU", "fresco": "E-FRESCO (this study)"},
         "id": {"random_selection": "Acak", "energy_only_cs": "Energi saja", "latency_only_cs": "Latensi saja",
                "fixed_weight_cs": "Bobot tetap", "adaptive_weight": "Bobot adaptif",
                "rpow_d10": "rpow-d", "oort": "Oort",
                "yang_aou": "Yang AoU", "fresco": "E-FRESCO"}}
CLASSES = ["wearable", "room_hub", "caregiver_pc"]
CLASS_LABEL = {"en": {"wearable": "Wearable", "room_hub": "Room hub", "caregiver_pc": "Caregiver PC"},
               "id": {"wearable": "Wearable", "room_hub": "Hub ruangan", "caregiver_pc": "PC perawat"}}
BINS = ["1", "2-4", "5-19", "20+"]
GROUP_COLOR = {"main": RED, "variant": ORANGE, "sota": BLUE, "heur": GREEN, "ref": LGREY}
MARKERS = ["o", "s", "^", "v", "D", "P", "X", "<", ">", "h"]
TX = {
    "en": {"round": "Round (30 min each; shaded = night)", "acc_med": "Test accuracy (median, 30 seeds)",
           "tau": "Target accuracy (median)", "cum_e": "Cumulative energy (J)",
           "acc_s": "Smoothed accuracy (median)", "B": "Energy budget B", "end": "End of run",
           "f1a": "(a) Energy saving of E-FRESCO", "f1a_y": "Saving (%, median)", "e2t": "To target",
           "tot": "Total", "f1b": "(b) Final accuracy difference", "f1b_y": "E-FRESCO minus method (pp)",
           "f4a": "(a) Energy to target (number = censored seeds)", "f4a_y": "Energy (J)",
           "f4b": "(b) Accuracy within budget", "f4b_y": "Accuracy",
           "f5_x": "Total energy (J, median)", "f5_y": "Final accuracy (median)", "pareto": "Pareto front",
           "f6a": "(a) Virtual queues", "Q": "Budget queue Q", "Q_y": "Q (round budgets)",
           "Z": "Mean freshness queue Z", "Z_y": "Mean Z", "f6b": "(b) Cumulative deviation from budget",
           "D_y": "Deviation (J)", "iqr": "median and IQR", "age": "Age bin (rounds)", "ell": "Median error ell",
           "wall": "Wall-clock age", "avail": "Available age",
           "na": "n/a", "na_note": "n/a: cell not valid (too few observations)",
           "n": "Number of clients N", "ms": "select() time (ms)"},
    "id": {"round": "Ronde (30 menit; arsiran = malam)", "acc_med": "Akurasi uji (median, 30 seed)",
           "tau": "Target akurasi (median)", "cum_e": "Energi kumulatif (J)",
           "acc_s": "Akurasi terhaluskan (median)", "B": "Anggaran energi B", "end": "Akhir run",
           "f1a": "(a) Penghematan energi E-FRESCO", "f1a_y": "Penghematan (%, median)", "e2t": "Sampai target",
           "tot": "Total", "f1b": "(b) Selisih akurasi akhir", "f1b_y": "E-FRESCO dikurangi metode (pp)",
           "f4a": "(a) M1: energi sampai target (angka = seed tersensor)", "f4a_y": "Energi (J)",
           "f4b": "(b) M2: akurasi dalam anggaran energi", "f4b_y": "Akurasi",
           "f5_x": "Energi total (J, median)", "f5_y": "Akurasi akhir (median)", "pareto": "Front Pareto",
           "f6a": "(a) Antrean virtual", "Q": "Antrean anggaran Q", "Q_y": "Q (anggaran ronde)",
           "Z": "Rerata antrean kesegaran Z", "Z_y": "Rerata Z", "f6b": "(b) Deviasi kumulatif dari anggaran",
           "D_y": "Deviation (J)", "iqr": "median dan IQR", "age": "Kelompok usia (ronde)", "ell": "Median galat ell",
           "wall": "Usia jam dinding", "avail": "Usia tersedia",
           "na": "t/a", "na_note": "t/a: sel tidak valid (pengamatan terlalu sedikit)",
           "n": "Jumlah klien N", "ms": "Waktu select() (ms)"},
}


def set_style(lang):
    f = STYLE[lang]["font"]
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": f, "axes.titlesize": f, "axes.labelsize": f,
        "xtick.labelsize": f - 1, "ytick.labelsize": f - 1, "legend.fontsize": f - 1,
        "axes.linewidth": 0.6, "lines.linewidth": 1.2, "legend.frameon": False,
        "savefig.facecolor": "white", "figure.facecolor": "white"})


def sha16_lf(raw):
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()[:16]


def load_inputs():
    data, sha = {}, {}
    for fn, want in INPUTS.items():
        with open(fn, "rb") as fh:
            raw = fh.read()
        h = sha16_lf(raw)
        if want is not None and h != want:
            raise SystemExit(f"BERHENTI: hash {fn} {h} != {want}")
        data[fn], sha[fn] = json.loads(raw), h
    return data, sha


def night_segments(night):
    segs, start = [], None
    for i, n in enumerate(night, start=1):
        if n and start is None:
            start = i
        if not n and start is not None:
            segs.append((start - 0.5, i - 0.5))
            start = None
    if start is not None:
        segs.append((start - 0.5, len(night) + 0.5))
    return segs


def acc_on_grid(acc_s, energy_cum, acc0, grid):
    """Akurasi pada ronde terakhir dengan energi kumulatif <= g (definisi M2); acc0 bila belum ada."""
    idx = np.searchsorted(np.asarray(energy_cum, dtype=float), grid, side="right") - 1
    a = np.asarray(acc_s, dtype=float)
    return np.where(idx >= 0, a[np.clip(idx, 0, None)], acc0)


def method_group(m):
    if m == "fresco":
        return "main"
    if m.startswith("fresco_"):
        return "variant"
    if m in ("oort", "rpow_d10", "yang_aou"):
        return "sota"
    if m in ("no_selection", "oracle_fixed_weight"):
        return "ref"
    return "heur"


def fig_new(lang, width, height_cm):
    w = STYLE[lang]["w1" if width == 1 else "w2"]
    return plt.figure(figsize=(w, height_cm * CM), layout="constrained")


def shade(ax, night):
    for s0, s1 in night_segments(night):
        ax.axvspan(s0, s1, color=NIGHT, lw=0, zorder=0)


def save(fig, lang, name, outputs):
    for ext, kw in (("pdf", {"metadata": {"CreationDate": None, "Producer": None, "Creator": None}}),
                    ("png", {"dpi": 300, "metadata": {"Software": None}})):
        p = os.path.join(OUTDIR, lang, f"{name}.{ext}")
        fig.savefig(p, **kw)
        outputs.append(p)
    plt.close(fig)


def f1(R, lang, outputs):
    T = TX[lang]
    ms = ["oort", "rpow_d10", "yang_aou", "random_selection"]
    rows, x, w = R["rows"], np.arange(4), 0.38
    fig = fig_new(lang, 1, 11.0)
    fig.get_layout_engine().set(h_pad=0.12)
    a, b = fig.subplots(2, 1)
    a.bar(x - w / 2, [rows[m]["m1_energy_saving_pct_median"] for m in ms], w, color=BLUE, label=T["e2t"])
    a.bar(x + w / 2, [rows[m]["energy_total_saving_pct_median"] for m in ms], w, color=ORANGE, label=T["tot"])
    a.axhline(0, color="k", lw=0.6)
    a.set_xticks(x, [SHORT[lang][m] for m in ms])
    a.set_ylabel(T["f1a_y"])
    a.set_title(T["f1a"])
    a.legend(loc="upper left", ncol=2)
    a.set_ylim(top=a.get_ylim()[1] * 1.25)
    b.bar(x, [rows[m]["acc_final_pp_mean"] for m in ms], 0.55, color=GREEN)
    b.axhline(0, color="k", lw=0.6)
    b.set_xticks(x, [SHORT[lang][m] for m in ms])
    b.set_ylabel(T["f1b_y"])
    b.set_title(T["f1b"])
    save(fig, lang, "F1_vs_sota", outputs)


def f2(K, night, lang, outputs):
    T = TX[lang]
    n = len(K["runs"]["fresco"][0]["acc"])
    t = np.arange(1, n + 1)
    fig = fig_new(lang, 2, STYLE[lang]["h_f2"])
    ax = fig.subplots()
    shade(ax, night)
    for m in CURVE:
        A = np.array([r["acc"] for r in K["runs"][m]], dtype=float)
        ax.plot(t, np.median(A, 0), color=COLOR[m], ls=LS[m], lw=1.8 if m == "fresco" else 1.1,
                label=nt.mlabel(m, lang))
        if m == "fresco":
            lo, hi = np.percentile(A, [25, 75], 0)
            ax.fill_between(t, lo, hi, color=COLOR[m], alpha=0.15, lw=0)
    if "no_selection" in K["runs"]:   # acuan upper bound (SPEC 9.27, 9.31), bukan pembanding
        A = np.array([r["acc"] for r in K["runs"]["no_selection"]], dtype=float)
        ax.plot(t, np.median(A, 0), color="#7B3294", lw=0.9, ls=(0, (4, 1.5)),
                label=nt.mlabel("no_selection", lang))
    tau = float(np.median([c["tau"] for c in K["seeds_ctx"]]))
    ax.axhline(tau, ls="--", color="k", lw=0.7, label=T["tau"])
    ax.set_xlim(1, n)
    ax.set_xlabel(T["round"])
    ax.set_ylabel(T["acc_med"])
    fig.legend(loc="outside lower center", ncol=STYLE[lang]["ncol_f2"])
    save(fig, lang, "F2_accuracy_per_round", outputs)


def f3(K, lang, outputs):
    T = TX[lang]
    med_tot = {m: float(np.median([np.sum(r["round_energy"]) for r in K["runs"][m]])) for m in CURVE}
    grid = np.linspace(0.0, max(med_tot.values()), 200)
    fig = fig_new(lang, 1, 10.5)
    ax = fig.subplots()
    for m in CURVE:
        G = np.median([acc_on_grid(mt.smooth3(np.asarray(r["acc"], dtype=float)), np.cumsum(r["round_energy"]),
                                   c["acc0"], grid) for r, c in zip(K["runs"][m], K["seeds_ctx"])], 0)
        ax.plot(grid, G, color=COLOR[m], ls=LS[m], lw=1.8 if m == "fresco" else 1.1, label=SHORT[lang][m])
        k = int(np.searchsorted(grid, med_tot[m], side="right") - 1)
        ax.plot(grid[k], G[k], marker="o", ms=4, color=COLOR[m], mec="k", mew=0.4, ls="none")
    B = float(np.median([c["budget"] for c in K["seeds_ctx"]]))
    ax.axvline(B, ls=":", color="k", lw=0.9, label=T["B"])
    ax.plot([], [], marker="o", ms=4, color="w", mec="k", mew=0.6, ls="none", label=T["end"])
    ax.set_xlabel(T["cum_e"])
    ax.set_ylabel(T["acc_s"])
    fig.legend(loc="outside lower center", ncol=2, handlelength=1.8, columnspacing=1.0)
    save(fig, lang, "F3_accuracy_vs_energy", outputs)


def f4(K, lang, outputs):
    T = TX[lang]
    rho, smooth, bscale, _delta, akey = an.SETTINGS["utama"]
    ms = list(kf.UTAMA) + ["fresco"]
    e_lists, m2_lists, cens = [], [], []
    for m in ms:
        mm = an.method_metrics(K, m, rho, smooth, bscale, akey)
        e = [x["m1"]["energy"] for x in mm if x["m1"]["reached"]]
        e_lists.append(e if e else [np.nan])
        cens.append(len(mm) - len(e))
        m2_lists.append([x["m2"]["acc"] for x in mm])
    cols = [COLOR.get(m, GROUP_COLOR[method_group(m)]) for m in ms]

    names = {m: nt.mlabel(m, lang) for m in ms}   # nama sama dengan tabel T1-T5
    fs = STYLE[lang]["font"]
    with plt.rc_context({"font.size": fs, "axes.titlesize": fs, "axes.labelsize": fs,
                         "xtick.labelsize": fs, "ytick.labelsize": fs}):
        fig = fig_new(lang, 2, 12.5)
        a, b = fig.subplots(2, 1, sharex=True)
        for ax, data in ((a, e_lists), (b, m2_lists)):
            bp = ax.boxplot(data, patch_artist=True, widths=0.6, flierprops={"ms": 3.5},
                            medianprops={"color": "w", "lw": 1.8})
            for patch, c in zip(bp["boxes"], cols):
                patch.set_facecolor(c)
                patch.set_edgecolor("k")
                patch.set_linewidth(0.8)
        lo, hi = a.get_ylim()
        a.set_ylim(lo - 0.15 * (hi - lo), hi)
        for i, c in enumerate(cens, start=1):
            a.text(i, 0.02, str(c), transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=fs)
        a.set_ylabel(T["f4a_y"])
        a.set_title(T["f4a"])
        b.set_ylabel(T["f4b_y"])
        b.set_title(T["f4b"])
        b.set_xticks(range(1, len(ms) + 1), [names[m] for m in ms], rotation=30, ha="right")
        save(fig, lang, "F4_boxplot_m1_m2", outputs)


def f5(ak, lang, outputs):
    T = TX[lang]
    tampil = ["no_selection"] + list(kf.UTAMA) + ["fresco"]   # SPEC 9.32
    pts = {m: ak["pareto_points"][m] for m in tampil if m in ak["pareto_points"]}
    front = {m for m, (e, a) in pts.items()
             if not any(e2 <= e and a2 >= a and (e2 < e or a2 > a) for m2, (e2, a2) in pts.items() if m2 != m)}
    count = {}
    fig = fig_new(lang, 2, STYLE[lang]["h_f5"])
    ax = fig.subplots()
    fr = sorted((pts[m][0], pts[m][1]) for m in front)
    ax.plot([p[0] for p in fr], [p[1] for p in fr], color="k", lw=0.8, ls="--", label=T["pareto"], zorder=1)
    for m in tampil:
        if m not in pts:
            continue
        e, acc = pts[m]
        g = method_group(m)
        if m == "fresco":
            mk = "*"
        else:
            mk = MARKERS[count.get(g, 0) % len(MARKERS)]
            count[g] = count.get(g, 0) + 1
        ax.scatter(e, acc, s=90 if m == "fresco" else 30, marker=mk, color=GROUP_COLOR[g],
                   edgecolors="k" if m in front else "w", linewidths=0.7, zorder=4 if m == "fresco" else 3,
                   label=nt.mlabel(m, lang))
    ax.set_xlabel(T["f5_x"])
    ax.set_ylabel(T["f5_y"])
    fig.legend(loc="outside lower center", ncol=STYLE[lang]["ncol_f5"])
    save(fig, lang, "F5_pareto", outputs)


def queue_arrays(K):
    e_bar = float(K["config"]["e_bar"])
    Qs, Zs, Ds = [], [], []
    for rec in K["runs"]["fresco"]:
        p = os.path.join(kf.RAW_DIR, f"fresco__{rec['seed']}.json.gz")
        with open(p, "rb") as fh:
            blob = fh.read()
        if hashlib.sha256(blob).hexdigest()[:16] != rec["raw_sha16"]:
            raise SystemExit(f"BERHENTI: raw_sha16 tidak cocok: {p}")
        rs = json.loads(gzip.decompress(blob).decode("utf-8"))["rounds"]
        Qs.append([float(x["queues"]["Q"]) for x in rs])
        Zs.append([float(np.mean(x["queues"]["Z"])) for x in rs])
        Ds.append(np.cumsum(np.asarray(rec["round_energy"], dtype=float) - e_bar))
    return np.array(Qs), np.array(Zs), np.array(Ds)


def f6(QZD, night, lang, outputs):
    T = TX[lang]
    Qs, Zs, Ds = QZD
    t = np.arange(1, Qs.shape[1] + 1)
    fig = fig_new(lang, 1, 12.0)
    a, b = fig.subplots(2, 1, sharex=True)
    shade(a, night)
    shade(b, night)
    h1 = a.plot(t, np.median(Qs, 0), color=SOFT["Q"], lw=1.4, label=T["Q"])
    a.fill_between(t, *np.percentile(Qs, [25, 75], 0), color=SOFT["Q"], alpha=0.2, lw=0)
    a.set_ylabel(T["Q_y"])
    a2 = a.twinx()
    h2 = a2.plot(t, np.median(Zs, 0), color=SOFT["Z"], lw=1.2, ls="--", label=T["Z"])
    a2.set_ylabel(T["Z_y"])
    a.legend(h1 + h2, [h.get_label() for h in h1 + h2], loc="upper left")
    a.set_title(T["f6a"])
    b.plot(t, np.median(Ds, 0), color=SOFT["D"], lw=1.4, label=T["iqr"])
    b.fill_between(t, *np.percentile(Ds, [25, 75], 0), color=SOFT["D"], alpha=0.2, lw=0)
    b.axhline(0, color="k", lw=0.6)
    b.set_ylabel(T["D_y"])
    b.set_xlabel(T["round"])
    b.set_title(T["f6b"])
    b.legend(loc="upper left")
    b.set_xlim(1, len(t))
    save(fig, lang, "F6_queues_budget", outputs)


def f7(uji, diag, lang, outputs):
    T = TX[lang]
    fig = fig_new(lang, 1, 13.0)
    axs = fig.subplots(3, 1, sharex=True, sharey=True)
    x, w = np.arange(len(BINS)), 0.38
    series = ((-w / 2, uji["cells"], T["wall"], BLUE), (w / 2, diag["cells_avail"], T["avail"], ORANGE))
    for ax, c in zip(axs, CLASSES):
        for i, bn in enumerate(BINS):
            ok = [cells[f"{c}|{bn}"]["valid"] and cells[f"{c}|{bn}"]["median"] is not None
                  for _o, cells, _l, _c in series]
            if not any(ok):
                ax.text(i, 0.05, T["na"], ha="center", va="bottom", transform=ax.get_xaxis_transform())
                continue
            for (off, cells, lab, col), good in zip(series, ok):
                if good:
                    ax.bar(i + off, cells[f"{c}|{bn}"]["median"], w, color=col,
                           label=lab if (ax is axs[0] and i == 0) else None)
                else:
                    ax.text(i + off, 0.05, T["na"], ha="center", va="bottom", transform=ax.get_xaxis_transform())
        ax.set_title(CLASS_LABEL[lang][c], loc="left")
        ax.set_ylabel(T["ell"])
    axs[0].legend(loc="upper left", ncol=2)
    axs[0].set_ylim(top=axs[0].get_ylim()[1] * 1.3)
    axs[-1].set_xticks(x, BINS)
    axs[-1].set_xlim(-0.65, len(BINS) - 0.35)
    axs[-1].set_xlabel(T["age"] + "\n" + T["na_note"])
    save(fig, lang, "F7_ell_by_age", outputs)


def f8(ov, lang, outputs):
    T = TX[lang]
    res = ov["results"]
    ns = sorted(int(n) for n in next(iter(res.values())))
    fig = fig_new(lang, 1, 9.0)
    ax = fig.subplots()
    for m, cells in res.items():
        ok = [n for n in ns if cells[str(n)]["status"] == "ok"]
        med = np.array([cells[str(n)]["median_ms"] for n in ok])
        p95 = np.array([cells[str(n)]["p95_ms"] for n in ok])
        ax.errorbar(ok, med, yerr=[np.zeros_like(med), p95 - med], marker="o", ms=3, capsize=2,
                    color=COLOR.get(m), ls=LS.get(m, "-"), lw=1.8 if m == "fresco" else 1.1,
                    label=SHORT[lang][m])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(T["n"])
    ax.set_ylabel(T["ms"])
    ax.legend(loc="upper left")
    save(fig, lang, "F8_overhead_vs_n", outputs)


TABLES = [
    ("T1_per_comparator", lambda d, l: nt.t1_per_comparator(d["ringkas_ijies.json"], d["analisis_konfirmasi.json"], l)),
    ("T2_ablation", lambda d, l: nt.t2_ablation(d["analisis_7b.json"], l)),
    ("T3_sensitivity", lambda d, l: nt.t3_sensitivity(d["analisis_sensitivitas.json"], l)),
    ("T4_participation", lambda d, l: nt.t4_participation(d["analisis_7b.json"], l)),
    ("T4b_overhead", lambda d, l: nt.t4b_overhead(d["overhead_n.json"], l)),
    ("T5_absolute", lambda d, l: nt.t5_absolute(d["analisis_konfirmasi.json"], l)),
]


def make_tables(d, outputs, langs=LANGS):
    for lang in langs:
        os.makedirs(os.path.join(OUTDIR, lang), exist_ok=True)
        for name, fn in TABLES:
            h, rows = fn(d, lang)
            p = os.path.join(OUTDIR, lang, f"{name}.csv")
            nt.write_csv(p, h, rows)
            outputs.append(p)
            p = os.path.join(OUTDIR, lang, f"{name}.md")
            nt.write_md(p, h, rows, lang)
            outputs.append(p)


def make_figures(d, outputs, langs=LANGS):
    K = d["konfirmasi.json"]
    n = len(K["runs"]["fresco"][0]["acc"])
    nm = night_mask(merged_config())
    if nm.size != n + 1:
        raise SystemExit("BERHENTI: night_mask tidak sesuai T")
    night = nm[1:n + 1].astype(bool)
    QZD = queue_arrays(K)
    for lang in langs:
        os.makedirs(os.path.join(OUTDIR, lang), exist_ok=True)
        set_style(lang)
        f1(d["ringkas_ijies.json"], lang, outputs)
        f2(K, night, lang, outputs)
        f3(K, lang, outputs)
        f4(K, lang, outputs)
        f5(d["analisis_konfirmasi.json"], lang, outputs)
        f6(QZD, night, lang, outputs)
        f7(d["uji_ell_usia.json"], d["diag_usia_tersedia.json"], lang, outputs)
        f8(d["overhead_n.json"], lang, outputs)


def main(ulang=False):
    man = os.path.join(OUTDIR, "manifest.json")
    if os.path.exists(man) and not ulang:
        raise SystemExit(f"BERHENTI: {man} sudah ada; pakai --ulang bila memang membuat ulang.")
    if kf.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    head = kf.git("rev-parse", "HEAD")
    d, sha = load_inputs()
    os.makedirs(OUTDIR, exist_ok=True)
    outputs = []
    make_tables(d, outputs)
    make_figures(d, outputs)
    files = {}
    for p in outputs:
        with open(p, "rb") as fh:
            files[os.path.relpath(p, OUTDIR).replace("\\", "/")] = hashlib.sha256(fh.read()).hexdigest()[:16]
    m = {"spec": "9.21 + 9.21a + 9.21b + 9.21c", "git_head": head, "python": platform.python_version(),
         "matplotlib": matplotlib.__version__, "ulang": bool(ulang), "inputs": sha, "style": STYLE,
         "raw": "konfirmasi_raw/fresco__*.json.gz (raw_sha16 cocok dengan konfirmasi.json)",
         "outputs": files}
    text = json.dumps(m, ensure_ascii=False, indent=1)
    with open(man, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"selesai: {len(files)} berkas di {OUTDIR}/en dan {OUTDIR}/id; "
          f"sha256 manifest.json {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args not in ([], ["--ulang"]):
        raise SystemExit("pemakaian: py buat_gambar.py [--ulang]")
    main(ulang=bool(args))
