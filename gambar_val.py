"""gambar_val.py - SPEC 9.35: Gambar 2 (radar N=21, K=5) dan Gambar 3 (seri N dengan K=5) naskah
revisi, dari analisis_n_val.json. Fungsi fn5 dan series_fig dari gambar_n.py serta gaya dari
buat_gambar.py dipakai TANPA perubahan; hanya label rpow_d10 diganti menjadi
"Power-of-Choice (rpow-d)" (komentar reviewer R1.6) dan folder keluaran naskah_gambar_val/.
Pemakaian: py gambar_val.py   (--ulang untuk menimpa)"""
import hashlib
import json

import numpy as np
import matplotlib.pyplot as plt

import buat_gambar as bg
import gambar_n as gn
import konfirmasi as kf

IN = "analisis_n_val.json"
MANIFEST = "gambar_val_manifest.json"
bg.OUTDIR = "naskah_gambar_val"
for _lang in bg.LANGS:
    bg.SHORT[_lang]["rpow_d10"] = "Power-of-Choice (rpow-d)"


def fn5_val(d, lang, outs, titik, name, ncol=1):
    """Salinan gambar_n.fn5; beda: legenda satu kolom, tinggi 9,8 cm, diameter radar 4,6 cm,
    agar label panjang "Power-of-Choice (rpow-d)" dan label sumbu muat di lebar satu lajur (8,2 cm)."""
    fs = bg.STYLE[lang]["font"]
    sc = gn.radar_scores(d["analisis_n.json"]["titik"][titik]["deskriptif"])
    ang = np.linspace(0, 2 * np.pi, len(gn.RAD), endpoint=False).tolist()
    ang += ang[:1]
    W, H, D, TOP = bg.STYLE[lang]["w1"], 9.8 * bg.CM, 4.6 * bg.CM, 1.0 * bg.CM
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([(1 - D / W) / 2, 1 - (D + TOP) / H, D / W, D / H], polar=True)
    ax.set_theta_offset(np.pi / 2)
    for m in gn.RADAR_M:
        v = sc[m] + sc[m][:1]
        ax.plot(ang, v, color=gn.COLOR[m], ls=gn.LS[m], lw=1.8 if m == "fresco" else 1.0,
                label=bg.SHORT[lang][m])
        if m == "fresco":
            ax.fill(ang, v, color=gn.COLOR[m], alpha=0.12)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels([])
    for a, lab in zip(ang[:-1], gn.RADL[lang]):
        c, s_ = np.cos(a + np.pi / 2), np.sin(a + np.pi / 2)
        ha = "left" if c > 0.2 else ("right" if c < -0.2 else "center")
        va = "bottom" if s_ > 0.2 else ("top" if s_ < -0.2 else "center")
        ax.text(a, 1.12, lab, ha=ha, va=va, fontsize=fs - 1, linespacing=0.95, clip_on=False)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels([])
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=ncol, fontsize=fs - 1,
               columnspacing=1.0, handlelength=1.8)
    gn.save(fig, lang, name, outs)


def main():
    if kf.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    raw = open(IN, "rb").read()
    d = {"analisis_n.json": json.loads(raw)}       # kunci yang dibaca fungsi gambar_n
    outs = {}
    for lang in bg.LANGS:
        bg.set_style(lang)
        fn5_val(d, lang, outs, "utama_N21_K5", "F2_radar_N21_K5")      # Gambar 2 naskah
        gn.series_fig(d, gn.TETAP, lang, "F3_seri_N_K5", outs)          # Gambar 3 naskah
    man = {"spec": "9.35", "git_head": kf.git("rev-parse", "HEAD"),
           "input": {IN: bg.sha16_lf(raw)}, "label_rpow_d10": bg.SHORT["en"]["rpow_d10"],
           "radar_legend_ncol": 1, "radar_H_D_cm": [9.8, 4.6], "outputs": outs}
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=1)
    for p, h in outs.items():
        print(h, p)


if __name__ == "__main__":
    main()
