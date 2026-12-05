"""gambar_n.py - SPEC 9.25: gambar variasi jumlah klien N dan ringkasan (FN1-FN6), dua bahasa.
Membaca analisis_n.json dan analisis_sensitivitas.json (hash dikunci); gaya dari buat_gambar.py.
Tidak mengubah gambar F1-F8. Pemakaian: py gambar_n.py   (--ulang untuk menimpa FN*)"""
import hashlib
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import buat_gambar as bg
import konfirmasi as kf
from konfirmasi import UTAMA

INPUTS = {"analisis_n.json": "96a31d06039e73b6", "analisis_sensitivitas.json": "2a83b4961445a537"}
MANIFEST = "gambar_n_manifest.json"
PROP = ["f1_N10_K2", "f1_N15_K4", "utama_N21_K5"]
TETAP = ["f2_N10_K5", "f2_N15_K5", "utama_N21_K5"]
LINES = list(bg.CURVE)
COLOR = dict(bg.COLOR)
LS = dict(bg.LS)
RADAR_M = ["fresco", "energy_only_cs", "oort", "rpow_d10", "random_selection"]
RAD = [("m1_energy_median_reached", -1, "m1"), ("m2_acc_median", 1, "m2"), ("acc_final", 1, "acc"),
       ("macro_f1_final", 1, "f1"), ("worst_resident", 1, "worst"), ("jain", 1, "jain"),
       ("over_pos", -1, "over"), ("m1_reached_frac", 1, "reach")]
RADL = {"en": ["Energy\nto target", "Acc. within\nbudget", "Final\naccuracy", "Macro-F1",
               "Worst\nresidents", "Jain\nindex", "Budget\novershoot", "Target\nreached"],
        "id": ["Energi sampai\ntarget", "Akurasi dalam\nanggaran", "Akurasi\nakhir", "Macro-F1",
               "Penghuni\nterburuk", "Indeks\nJain", "Pelampauan\nanggaran", "Target\ntercapai"]}
LABEL_POS = {"f1_N10_K2": (-4, 5, "right"), "utama_N21_K5": (4, 5, "left"), "d2_K3": (0, -13, "center"),
             "f1_N15_K4": (6, -3, "left"), "f2_N15_K5": (-4, -13, "right"), "d2_K8": (4, -13, "left"),
             "f2_N10_K5": (-6, -3, "right")}
PANELS = [("m2_acc_median", "m2T"), ("m1_energy_median_reached", "m1T"), ("energy_total", "etT"),
          ("acc_final", "accT"), ("jain", "jainT"), ("round_time_s_median", "rtT")]
TX = {
    "en": {"n": "Number of clients N", "kn": "Selected share K/N (%)", "won": "Baselines beaten (of 8)",
           "prop": "K proportional", "fix": "K fixed at 5", "main": "Main configuration",
           "sens": "N = 21, other K", "m2T": "(a) Accuracy within budget",
           "m1T": "(b) Energy to target (J)", "etT": "(c) Total energy (J)", "accT": "(d) Final accuracy",
           "jainT": "(e) Jain index", "rtT": "(f) Round time (s)", "m1": "Energy to target",
           "m2": "Acc. within budget", "acc": "Final accuracy", "f1": "Macro-F1", "worst": "Worst residents",
           "jain": "Jain index", "over": "Budget overshoot", "reach": "Target reached",
           "win": "Superior", "tie": "Not superior, no significant loss",
           "loss": "Significantly worse (M1 or M2)"},
    "id": {"n": "Jumlah klien N", "kn": "Porsi klien terpilih K/N (%)",
           "won": "Pembanding dikalahkan (dari 8)", "prop": "K proporsional", "fix": "K tetap 5",
           "main": "Konfigurasi utama", "sens": "N = 21, K lain", "m2T": "(a) Akurasi dalam anggaran",
           "m1T": "(b) Energi sampai target (J)", "etT": "(c) Energi total (J)", "accT": "(d) Akurasi akhir",
           "jainT": "(e) Indeks Jain", "rtT": "(f) Waktu ronde (s)", "m1": "Energi sampai target",
           "m2": "Akurasi dlm anggaran", "acc": "Akurasi akhir", "f1": "Macro-F1",
           "worst": "Penghuni terburuk", "jain": "Indeks Jain", "over": "Pelampauan anggaran",
           "reach": "Target tercapai", "win": "Unggul", "tie": "Tidak unggul, tanpa kalah signifikan",
           "loss": "Kalah signifikan (M1 atau M2)"},
}


def load():
    d = {}
    for f, h in INPUTS.items():
        raw = open(f, "rb").read()
        if bg.sha16_lf(raw) != h:
            raise SystemExit(f"BERHENTI: hash {f} != {h}")
        d[f] = json.loads(raw)
    return d


def save(fig, lang, name, outs):
    out_dir = os.path.join(bg.OUTDIR, lang)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        if os.path.exists(p) and "--ulang" not in sys.argv:
            raise SystemExit(f"BERHENTI: {p} sudah ada (pakai --ulang)")
        kw = {"metadata": {"CreationDate": None}} if ext == "pdf" else {"dpi": 300}
        fig.savefig(p, **kw)
        outs[p.replace(os.sep, "/")] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    plt.close(fig)


def semua_titik(d):
    A, S = d["analisis_n.json"]["titik"], d["analisis_sensitivitas.json"]["faktor"]
    out = []
    for k, t in A.items():
        seri = "utama" if k.startswith("utama") else ("prop" if k.startswith("f1") else "tetap")
        out.append({"id": k, "N": t["N"], "K": t["K"], "unggul": t["unggul_n"],
                    "jud": t["judgement"], "seri": seri})
    for k, kk in (("d2_K3", 3), ("d2_K8", 8)):
        out.append({"id": k, "N": 21, "K": kk, "unggul": S[k]["unggul_n"],
                    "jud": S[k]["judgement"], "seri": "k21"})
    return sorted(out, key=lambda p: p["K"] / p["N"])


def fn1(d, lang, outs):
    T, A, fs = TX[lang], d["analisis_n.json"]["titik"], bg.STYLE[lang]["font"]
    fig, ax = plt.subplots(figsize=(bg.STYLE[lang]["w1"], 7.0 * bg.CM), layout="constrained")
    for keys, lab, mk, c, dy in ((PROP, T["prop"], "o", bg.RED, 5), (TETAP, T["fix"], "s", bg.BLUE, -12)):
        x, y = [A[k]["N"] for k in keys], [A[k]["unggul_n"] for k in keys]
        ax.plot(x, y, marker=mk, color=c, label=lab)
        for k, xi, yi in zip(keys, x, y):
            if not (keys is TETAP and k.startswith("utama")):
                ax.annotate(f"K={A[k]['K']}", (xi, yi), textcoords="offset points",
                            xytext=(4, dy), fontsize=fs - 1)
    ax.set_xticks([10, 15, 21])
    ax.set_xlim(9, 23)
    ax.set_ylim(0, len(UTAMA) + 1.2)
    ax.set_yticks(range(0, len(UTAMA) + 1))
    ax.set_xlabel(T["n"])
    ax.set_ylabel(T["won"])
    fig.legend(loc="outside upper center", ncol=2)
    save(fig, lang, "FN1_unggul_vs_N", outs)


def series_fig(d, keys, lang, name, outs):
    T, A = TX[lang], d["analisis_n.json"]["titik"]
    N = [A[k]["N"] for k in keys]
    fig, axs = plt.subplots(2, 3, figsize=(bg.STYLE[lang]["w2"], 12 * bg.CM))
    for ax, (key, lab) in zip(axs.flat, PANELS):
        for m in LINES:
            y = [A[k]["deskriptif"][m][key] for k in keys]
            y = [np.nan if v is None else v for v in y]
            ax.plot(N, y, color=COLOR[m], ls=LS[m], marker="o", ms=3,
                    lw=1.8 if m == "fresco" else 1.0, zorder=3 if m == "fresco" else 2,
                    label=bg.SHORT[lang][m])
        ax.set_title(T[lab], loc="left")
        ax.set_xticks(N)
        ax.set_xticklabels([f"{A[k]['N']}\nK={A[k]['K']}" for k in keys])
    for ax in axs[1]:
        ax.set_xlabel(T["n"])
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, lang, name, outs)


def fn4(d, lang, outs):
    T, fs = TX[lang], bg.STYLE[lang]["font"]
    sty = {"prop": ("o", bg.RED, T["prop"]), "tetap": ("s", bg.BLUE, T["fix"]),
           "utama": ("D", "black", T["main"]), "k21": ("^", bg.GREEN, T["sens"])}
    fig, ax = plt.subplots(figsize=(bg.STYLE[lang]["w1"], 7.5 * bg.CM), layout="constrained")
    seen = set()
    for p in semua_titik(d):
        mk, c, lab = sty[p["seri"]]
        x = p["K"] / p["N"] * 100
        ax.scatter(x, p["unggul"], marker=mk, color=c, s=24, zorder=3,
                   label=None if p["seri"] in seen else lab)
        seen.add(p["seri"])
        dx, dy, ha = LABEL_POS.get(p["id"], (4, -12, "left"))
        ax.annotate(f"N{p['N']},K{p['K']}", (x, p["unggul"]), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, fontsize=fs - 1)
    ax.set_xlabel(T["kn"])
    ax.set_ylabel(T["won"])
    ax.set_xlim(8, 56)
    ax.set_ylim(0, len(UTAMA) + 1.2)
    ax.set_yticks(range(0, len(UTAMA) + 1))
    fig.legend(loc="outside upper center", ncol=2, fontsize=fs - 1)
    save(fig, lang, "FN4_unggul_vs_KN", outs)


def radar_scores(desk):
    ms = UTAMA + ["fresco"]
    val = {m: dict(desk[m], over_pos=max(desk[m]["overshoot_median"], 0.0)) for m in ms}
    sc = {m: [] for m in ms}
    for key, sgn, _ in RAD:
        x = np.array([np.nan if val[m][key] is None else val[m][key] for m in ms], float)
        best, worst = (np.nanmax(x), np.nanmin(x)) if sgn > 0 else (np.nanmin(x), np.nanmax(x))
        for m, xi in zip(ms, x):
            if np.isnan(xi):
                sc[m].append(0.0)
            elif best == worst:
                sc[m].append(1.0)
            else:
                sc[m].append(float((xi - worst) / (best - worst)))
    return sc


def fn5(d, lang, outs, titik, name):
    fs = bg.STYLE[lang]["font"]
    sc = radar_scores(d["analisis_n.json"]["titik"][titik]["deskriptif"])
    ang = np.linspace(0, 2 * np.pi, len(RAD), endpoint=False).tolist()
    ang += ang[:1]
    W, H, D, TOP = bg.STYLE[lang]["w1"], 9.2 * bg.CM, 5.0 * bg.CM, 1.0 * bg.CM
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([(1 - D / W) / 2, 1 - (D + TOP) / H, D / W, D / H], polar=True)
    ax.set_theta_offset(np.pi / 2)
    for m in RADAR_M:
        v = sc[m] + sc[m][:1]
        ax.plot(ang, v, color=COLOR[m], ls=LS[m], lw=1.8 if m == "fresco" else 1.0,
                label=bg.SHORT[lang][m])
        if m == "fresco":
            ax.fill(ang, v, color=COLOR[m], alpha=0.12)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels([])
    for a, lab in zip(ang[:-1], RADL[lang]):
        c, s = np.cos(a + np.pi / 2), np.sin(a + np.pi / 2)
        ha = "left" if c > 0.2 else ("right" if c < -0.2 else "center")
        va = "bottom" if s > 0.2 else ("top" if s < -0.2 else "center")
        ax.text(a, 1.12, lab, ha=ha, va=va, fontsize=fs - 1, linespacing=0.95, clip_on=False)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels([])
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, fontsize=fs - 1,
               columnspacing=1.0, handlelength=1.8)
    save(fig, lang, name, outs)


def fn6(d, lang, outs):
    T, P = TX[lang], semua_titik(d)
    M = np.zeros((len(UTAMA), len(P)))
    for j, p in enumerate(P):
        for i, m in enumerate(UTAMA):
            jm = p["jud"][m]
            M[i, j] = 2 if jm["unggul"] else (0 if (jm["worse"]["m1"] or jm["worse"]["m2"]) else 1)
    tie = "#E6E6E6"
    fig, ax = plt.subplots(figsize=(bg.STYLE[lang]["w2"], 9 * bg.CM))
    ax.imshow(M, cmap=ListedColormap([bg.BLUE, tie, bg.RED]), vmin=0, vmax=2, aspect="auto")
    sym = {2: "+", 1: "=", 0: "\u2212"}
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = int(M[i, j])
            ax.text(j, i, sym[v], ha="center", va="center", color="black" if v == 1 else "white")
    for j, p in enumerate(P):
        ax.text(j, -0.75, f"{p['unggul']}/{len(UTAMA)}", ha="center", va="bottom")
    ax.set_ylim(len(UTAMA) - 0.5, -1.3)
    ax.set_yticks(range(len(UTAMA)))
    ax.set_yticklabels([bg.SHORT[lang][m] for m in UTAMA])
    ax.set_xticks(range(len(P)))
    ax.set_xticklabels([f"N={p['N']}\nK={p['K']}\n{p['K'] / p['N'] * 100:.0f}%" for p in P])
    ax.legend(handles=[Patch(color=bg.RED, label=T["win"]), Patch(color=tie, label=T["tie"]),
                       Patch(color=bg.BLUE, label=T["loss"])],
              loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    fig.tight_layout()
    save(fig, lang, "FN6_heatmap_unggul", outs)


def main():
    if kf.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    d, outs = load(), {}
    for lang in bg.LANGS:
        bg.set_style(lang)
        fn1(d, lang, outs)
        series_fig(d, PROP, lang, "FN2_seri_K_proporsional", outs)
        series_fig(d, TETAP, lang, "FN3_seri_K_tetap", outs)
        fn4(d, lang, outs)
        fn5(d, lang, outs, "utama_N21_K5", "FN5a_radar_N21_K5")
        fn5(d, lang, outs, "f1_N10_K2", "FN5b_radar_N10_K2")
        fn6(d, lang, outs)
    man = {"spec": "9.25", "git_head": kf.git("rev-parse", "HEAD"), "inputs": INPUTS, "outputs": outs}
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=1)
    for p, h in outs.items():
        print(h, p)


if __name__ == "__main__":
    main()