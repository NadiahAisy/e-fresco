"""naskah_tabel.py - Tahap 7.5 (SPEC 9.21 T1-T4; 9.21a T5, dua bahasa): tabel naskah dari JSON ber-hash.
Fungsi murni: tidak membaca berkas, tidak memeriksa hash (itu tugas buat_gambar.py).
Konvensi T1 (ringkas_ijies): nilai positif = E-FRESCO lebih baik daripada metode pada baris itu.
CSV memakai titik desimal (kedua bahasa); Markdown 'id' memakai koma desimal."""
import csv

import numpy as np

from konfirmasi import UTAMA

LANGS = ("en", "id")
SOTA = ["oort", "rpow_d10", "yang_aou"]
LABEL = {"random_selection": "Random", "no_selection": "All available (no selection)",
         "energy_only_cs": "Energy-only", "latency_only_cs": "Latency-only",
         "fixed_weight_cs": "Fixed-weight", "adaptive_weight": "Adaptive-weight",
         "oracle_fixed_weight": "Oracle fixed-weight",
         "rpow_d10": "rpow-d (d=10)", "oort": "Oort", "yang_aou": "Yang AoU", "fresco": "E-FRESCO",
         "yang_aou_a0": "Yang AoU (alpha=0)", "rpow_d10_rerata": "rpow-d (mean loss)",
         "fresco_slot_q2": "E-FRESCO slot (q=2)"}
LABEL_ID = {"random_selection": "Acak", "no_selection": "Semua tersedia (tanpa seleksi)",
            "energy_only_cs": "Energi saja", "latency_only_cs": "Latensi saja",
            "fixed_weight_cs": "Bobot tetap", "adaptive_weight": "Bobot adaptif",
            "oracle_fixed_weight": "Oracle bobot tetap",
            "rpow_d10_rerata": "rpow-d (rerata loss)"}
VLABEL = {"fresco_tanpa_Z": "w/o freshness queue Z", "fresco_Z_frek": "Z by participation frequency",
          "fresco_tanpa_Q": "w/o budget queue Q", "fresco_slot": "reserved slot instead of Z",
          "fresco_tanpa_hb": "w/o heartbeat", "fresco_latensi_last": "last-value latency estimate",
          "fresco_energi_rasio": "ratio energy estimate", "fresco_V2": "variant V2"}
VLABEL_ID = {"fresco_tanpa_Z": "tanpa antrean kesegaran Z", "fresco_Z_frek": "Z berdasar frekuensi partisipasi",
             "fresco_tanpa_Q": "tanpa antrean anggaran Q", "fresco_slot": "slot cadangan sebagai ganti Z",
             "fresco_tanpa_hb": "tanpa heartbeat", "fresco_latensi_last": "estimasi latensi nilai terakhir",
             "fresco_energi_rasio": "estimasi energi rasio", "fresco_V2": "varian V2"}
FLABEL = {"utama": "Main configuration", "c1_A2.0": "A_bar x2.0", "c1_A1.2": "A_bar x1.2",
          "c2_E0.6": "e_bar x0.6 (tighter budget)", "c2_E1.0": "e_bar x1.0 (looser budget)",
          "c3_yang_a0": "Yang alpha = 0", "c4_rpow_rerata": "rpow-d mean loss",
          "c5_slot_q2": "E-FRESCO slot q = 2", "d1_sigma0.10": "Device noise sigma_phi = 0.10",
          "d3_wearable0.7": "Wearable night availability 0.7", "d2_K3": "K = 3", "d2_K8": "K = 8"}
FLABEL_ID = {"utama": "Konfigurasi utama", "c1_A2.0": "A_bar x2,0", "c1_A1.2": "A_bar x1,2",
             "c2_E0.6": "e_bar x0,6 (anggaran lebih ketat)", "c2_E1.0": "e_bar x1,0 (anggaran lebih longgar)",
             "c3_yang_a0": "Yang alpha = 0", "c4_rpow_rerata": "rpow-d rerata loss",
             "c5_slot_q2": "E-FRESCO slot q = 2", "d1_sigma0.10": "Derau perangkat sigma_phi = 0,10",
             "d3_wearable0.7": "Ketersediaan wearable malam 0,7", "d2_K3": "K = 3", "d2_K8": "K = 8"}
YESNO = {"en": ("yes", "no"), "id": ("ya", "tidak")}
NA = {"en": "n/a", "id": "t/a"}
MEAN9 = {"en": "Mean of 8 comparators (descriptive)", "id": "Rerata 8 pembanding (deskriptif)"}
MEAN3 = {"en": "Mean of 3 SOTA (descriptive)", "id": "Rerata 3 SOTA (deskriptif)"}
T1_KEYS = ["m1_energy_saving_pct_median", "energy_total_saving_pct_median", "m2_pp_mean",
           "acc_final_pp_mean", "macro_f1_pp_mean", "worst_pp_mean"]
HEAD = {
    "T1": {"en": ["Method (E-FRESCO vs method)", "Energy-to-target saving (%, median)",
                  "Total energy saving (%, median)", "M2 diff. (pp, mean)", "Final acc. diff. (pp, mean)",
                  "Macro-F1 diff. (pp, mean)", "Worst-resident diff. (pp, mean)", "Superior",
                  "p_Holm M1", "p_Holm M2"],
           "id": ["Metode (E-FRESCO vs metode)", "Hemat energi ke target (%, median)",
                  "Hemat energi total (%, median)", "Selisih M2 (pp, rerata)", "Selisih akurasi akhir (pp, rerata)",
                  "Selisih macro-F1 (pp, rerata)", "Selisih penghuni terburuk (pp, rerata)", "Unggul",
                  "p_Holm M1", "p_Holm M2"]},
    "T2": {"en": ["Variant (E-FRESCO vs variant)", "M1 wins", "M1 losses", "p_Holm M1", "M2 diff. (pp, median)",
                  "p_Holm M2", "Final acc. diff. (pp, mean)", "Budget overshoot diff. r (pp, median)",
                  "Backlog diff. q_T (median)"],
           "id": ["Varian (E-FRESCO vs varian)", "M1 menang", "M1 kalah", "p_Holm M1", "Selisih M2 (pp, median)",
                  "p_Holm M2", "Selisih akurasi akhir (pp, rerata)", "Selisih pelampauan anggaran r (pp, median)",
                  "Selisih tunggakan q_T (median)"]},
    "T3": {"en": ["Factor", "Superior", "Family size", "Dominant", "E-FRESCO overshoot r (%, median)",
                  "E-FRESCO backlog q_T (median)", "E-FRESCO final acc. (median)", "Not superior to (failed condition)"],
           "id": ["Faktor", "Unggul", "Ukuran keluarga", "Dominan", "Pelampauan r E-FRESCO (%, median)",
                  "Tunggakan q_T E-FRESCO (median)", "Akurasi akhir E-FRESCO (median)",
                  "Tidak unggul atas (syarat gagal)"]},
    "T4": {"en": ["Method", "Jain index (median)", "n_eff of 21 (median)", "select() median (ms)",
                  "Heartbeat bytes per run (median)"],
           "id": ["Metode", "Indeks Jain (median)", "n_eff dari 21 (median)", "select() median (ms)",
                  "Byte heartbeat per run (median)"]},
    "T5": {"en": ["Method", "Final accuracy (median)", "Macro-F1 (median)", "Worst-resident accuracy (median)",
                  "Total energy (J, median)", "Seeds reaching target (%)"],
           "id": ["Metode", "Akurasi akhir (median)", "Macro-F1 (median)", "Akurasi penghuni terburuk (median)",
                  "Energi total (J, median)", "Seed mencapai target (%)"]},
}


def mlabel(m, lang="en"):
    if lang == "id" and m in LABEL_ID:
        return LABEL_ID[m]
    if m in LABEL:
        return LABEL[m]
    v = (VLABEL_ID if lang == "id" else VLABEL).get(m)
    return "E-FRESCO " + v if v else m


def flabel(f, lang="en"):
    return (FLABEL_ID if lang == "id" else FLABEL).get(f, f)


def t1_per_comparator(ringkas, ak, lang="en"):
    U, (yes, no) = ak["settings"]["utama"], YESNO[lang]
    rows = []
    for m in UTAMA:
        r, j = ringkas["rows"][m], U["judgement"][m]
        rows.append([mlabel(m, lang)] + [float(r[k]) for k in T1_KEYS] +
                    [yes if j["unggul"] else no, float(j["p_holm"]["m1"]), float(j["p_holm"]["m2"])])
    for lab, grp in ((MEAN9[lang], UTAMA), (MEAN3[lang], SOTA)):
        rows.append([lab] + [float(np.mean([ringkas["rows"][m][k] for m in grp])) for k in T1_KEYS] +
                    ["", None, None])
    return HEAD["T1"][lang], rows


def t2_ablation(a7, lang="en"):
    rows = []
    for v, a in a7["ablasi"].items():
        c, j = a["comparison"], a["judgement"]
        dq = a["d_qT_median_fresco_minus_v"]
        rows.append([(VLABEL_ID if lang == "id" else VLABEL).get(v, v), int(c["m1"]["wins"]),
                     int(c["m1"]["losses"]), float(j["p_holm"]["m1"]), float(c["m2"]["median"]) * 100,
                     float(j["p_holm"]["m2"]), float(c["acc"]["mean"]) * 100,
                     float(a["d_r_median_fresco_minus_v"]) * 100, None if dq is None else float(dq)])
    return HEAD["T2"][lang], rows


def reason(j):
    r = ",".join(k for k, ok in (("a", j["a"]), ("b", j["b"])) if not ok)
    return r or "c"


def t3_sensitivity(asj, lang="en"):
    yes, no = YESNO[lang]
    rows = []
    for f, blk in [("utama", asj["utama"])] + list(asj["faktor"].items()):
        fb = blk["fresco_budget"]
        nu = "; ".join(f"{mlabel(x, lang)} ({reason(blk['judgement'][x])})" for x in blk["tidak_unggul"])
        rows.append([flabel(f, lang), int(blk["unggul_n"]), int(blk["family_size"]),
                     yes if blk["dominan"] else no, float(fb["r_median"]) * 100,
                     float(fb["q_T_median"]), float(fb["acc_final_median"]), nu or "-"])
    return HEAD["T3"][lang], rows


def t4_participation(a7, lang="en"):
    rows = []
    for m in UTAMA + ["fresco"]:
        d = a7["deskriptif_9_19h"][m]
        rows.append([mlabel(m, lang), float(d["jain"]["median"]), float(d["n_eff"]["median"]),
                     float(d["select_ms_median"]), float(d["hb_bytes_median"])])
    return HEAD["T4"][lang], rows


def num(x, lang="en", nd=3):
    s = f"{x:.{nd}f}"
    return s.replace(".", ",") if lang == "id" else s


def t4b_overhead(ov, lang="en"):
    res = ov["results"]
    ns = sorted(next(iter(res.values())).keys(), key=int)
    head = [HEAD["T4"][lang][0]] + [f"N={n} median / p95 (ms)" for n in ns]
    rows = []
    for m, cells in res.items():
        row = [mlabel(m, lang)]
        for n in ns:
            c = cells[n]
            row.append(f"{num(c['median_ms'], lang)} / {num(c['p95_ms'], lang)}" if c["status"] == "ok"
                       else NA[lang])
        rows.append(row)
    return head, rows


def t5_absolute(ak, lang="en"):
    rows = []
    ref = ["no_selection"] if "no_selection" in ak["descriptive"] else []
    for m in ref + UTAMA + ["fresco"]:
        d = ak["descriptive"][m]
        lab = mlabel(m, lang)
        if m == "no_selection":
            lab += " (reference)" if lang == "en" else " (acuan)"
        rows.append([lab, float(d["acc_final"]["median"]), float(d["macro_f1"]["median"]),
                     float(d["worst_resident"]["median"]), float(d["energy_total"]["median"]),
                     float(d["m1_reached_frac"]) * 100])
    return HEAD["T5"][lang], rows


def fmt(v, lang="en"):
    if v is None:
        return ""
    if isinstance(v, bool):
        return YESNO[lang][0] if v else YESNO[lang][1]
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return num(v, lang, 4 if abs(v) < 1 else 2)
    return str(v)


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        for r in rows:
            w.writerow(["" if v is None else v for v in r])


def write_md(path, head, rows, lang="en"):
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(fmt(v, lang) for v in r) + " |" for r in rows]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")