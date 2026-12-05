"""gambar_r25_gabung.py - menggabungkan Gambar kurva (kurva_r25b.json) dan trade-off (tradeoff_r25.json)
menjadi satu gambar 2x2, panel (a)-(d). Hanya membaca json yang sudah di-commit; tidak menghitung ulang.
Keluaran: Gambar_r25_gabung.png"""
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHA = {"kurva_r25b.json": "30b054e41b398f4d", "tradeoff_r25.json": "a88dd7d58fd91fa4"}
NAMA = {"fresco": "E-FRESCO", "wics": "WICS", "eacs_fl": "EACS-FL", "oldest_energy": "Oldest-eligible",
        "random_selection": "Random", "oort": "Oort", "yang_aou": "Age-based", "fresco_tanpa_Z": "No waiting queue",
        "fresco_Z_frek": "Frequency queue"}


def muat(p):
    raw = open(p, "rb").read().replace(b"\r\n", b"\n")
    h = hashlib.sha256(raw).hexdigest()[:16]
    if h != SHA[p]:
        raise SystemExit(f"BERHENTI: sha {p} {h} != {SHA[p]}")
    return json.loads(raw)


def main():
    K, T = muat("kurva_r25b.json"), muat("tradeoff_r25.json")
    F = K["f"]
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 8})
    fig, ax = plt.subplots(2, 2, figsize=(17 / 2.54, 11.5 / 2.54))
    pilih = [("fresco", "k", "-"), ("wics", "#1f77b4", "--"), ("eacs_fl", "#2ca02c", "-."),
             ("oldest_energy", "#9467bd", ":"), ("random_selection", "#7f7f7f", "--"), ("oort", "#ff7f0e", "-."),
             ("yang_aou", "#8c564b", ":"), ("fresco_tanpa_Z", "#d62728", "--")]
    for m, c, ls in pilih:
        d = K["metode"][m]
        lw = 1.2 if m == "fresco" else 0.9
        ax[0, 0].plot(F, [100 * x["median"] for x in d["acc"]], color=c, ls=ls, lw=lw, label=NAMA[m])
        ax[0, 0].fill_between(F, [100 * x["ci95"][0] for x in d["acc"]], [100 * x["ci95"][1] for x in d["acc"]],
                              color=c, alpha=0.12, lw=0)
        ax[0, 1].plot(F, [100 * v for v in d["frac_reached"]], color=c, ls=ls, lw=lw)
    ax[0, 0].set(xlabel="Energy spent / budget", ylabel="Smoothed accuracy (%)", title="(a) Accuracy when stopped")
    ax[0, 1].set(xlabel="Energy spent / budget", ylabel="Runs reaching target (%)", title="(b) Target reached")
    for a in ax[0]:
        a.axvline(1.0, color="0.6", lw=0.6)
    ax[0, 0].legend(fontsize=6, ncol=2, loc="lower right", frameon=False)
    gaya = {"fresco": ("k", "o", "-"), "fresco_tanpa_Z": ("#d62728", "s", "--"), "fresco_Z_frek": ("#1f77b4", "^", "-.")}
    for m, (c, mk, ls) in gaya.items():
        pts = [t for t in T["titik"] if t["metode"] == m and t["label"].startswith("E")]
        x = [float(t["label"][1:]) for t in pts]
        for k, a, sc in (("max_elig", ax[1, 0], 1), ("frac_over", ax[1, 1], 100)):
            s = [t["ringkas"][k] for t in pts]
            y = [sc * v["median"] for v in s]
            a.errorbar(x, y, yerr=[[sc * (v["median"] - v["ci95"][0]) for v in s], [sc * (v["ci95"][1] - v["median"]) for v in s]],
                       color=c, marker=mk, ls=ls, lw=0.9, ms=4, capsize=2, label=NAMA[m])
    ax[1, 0].set(xlabel="Energy allowance factor", ylabel="Longest eligible wait (rounds)", title="(c) Longest wait")
    ax[1, 1].set(xlabel="Energy allowance factor", ylabel="Client-rounds above target (%)", title="(d) Waits above target")
    ax[1, 0].legend(fontsize=6, frameon=False)
    for a in ax.flat:
        a.grid(alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig("Gambar_r25_gabung.png", dpi=300)
    print("gambar Gambar_r25_gabung.png")


if __name__ == "__main__":
    main()
