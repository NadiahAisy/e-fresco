"""analisis_n.py - SPEC 9.25: analisis variasi jumlah klien N (hasil sekunder).
Membaca sens_f*.json (hash dikunci), menilai dengan aturan 9.18/9.20f (judge_block),
dan meringkas median indikator per metode. Tidak mengubah analisis lain."""
import gzip
import hashlib
import json
import os
import platform

import numpy as np

import analisis_sensitivitas as asv
import konfirmasi as kf
import sensitivitas as sv
from konfirmasi import UTAMA

OUT = "analisis_n.json"
SENS_N = {"f1_N10_K2": "3083ebf94fab8bab", "f1_N15_K4": "65400b412b4ef0f3",
          "f2_N10_K5": "698f8be75dc7870b", "f2_N15_K5": "119b32b497ca6f27"}
SERI = {"f1_N10_K2": ("K proporsional", 10, 2), "f1_N15_K4": ("K proporsional", 15, 4),
        "f2_N10_K5": ("K tetap", 10, 5), "f2_N15_K5": ("K tetap", 15, 5)}
PLOT = ["no_selection"] + UTAMA + ["fresco"]
KUNCI = ["acc_final", "macro_f1_final", "worst_resident", "jain", "n_eff", "energy_total"]
KONF_RAW = kf.RAW_DIR


def round_time(raw_dir, m, seeds, runs):
    """Median (atas seed) dari median waktu ronde per run (detik, ronde > 0).
    Hash run mentah dicocokkan. None bila data mentah tidak tersedia."""
    vals = []
    for i, seed in enumerate(seeds):
        p = os.path.join(raw_dir, f"{m}__{seed}.json.gz")
        if not os.path.exists(p):
            return None
        with open(p, "rb") as fh:
            r = json.loads(gzip.decompress(fh.read()))
        if r["hash"] != runs[m][i]["hash"]:
            raise SystemExit(f"BERHENTI: hash run mentah {p} tidak cocok")
        rt = [float(x["round_time_s"]) for x in r["rounds"] if float(x["round_time_s"]) > 0]
        vals.append(float(np.median(rt)) if rt else 0.0)
    return float(np.median(vals))


def deskriptif(data, raw_dir):
    seeds = [c["seed"] for c in data["seeds_ctx"]]
    out = {}
    for m in PLOT:
        recs = data["runs"][m]
        met = [r["metrics"] for r in recs]
        e1 = [float(x["m1"]["energy"]) for x in met if x["m1"]["reached"]]
        d = {k: float(np.median([x[k] for x in met])) for k in KUNCI}
        d["m1_reached_frac"] = float(np.mean([bool(x["m1"]["reached"]) for x in met]))
        d["m1_energy_median_reached"] = float(np.median(e1)) if e1 else None
        d["m2_acc_median"] = float(np.median([x["m2"]["acc"] for x in met]))
        d["overshoot_median"] = float(np.median(
            [x["energy_total"] / c["budget"] - 1 for x, c in zip(met, data["seeds_ctx"])]))
        sm = [r.get("select_ms_median") for r in recs]
        d["select_ms_median"] = float(np.median(sm)) if None not in sm else None
        d["round_time_s_median"] = round_time(raw_dir, m, seeds, data["runs"])
        out[m] = d
    return out


def blok(data, raw_dir, seri, n, k, params=None):
    b = asv.judge_block(data, UTAMA)
    return {"seri": seri, "N": n, "K": k, "params": params,
            "unggul_n": b["unggul_n"], "tidak_unggul": b["tidak_unggul"],
            "judgement": b["judgement"], "comparisons": b["comparisons"],
            "fresco_budget": asv.fresco_budget(data), "deskriptif": deskriptif(data, raw_dir)}


def main():
    if kf.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    if "ISI" in SENS_N.values():
        raise SystemExit("BERHENTI: hash sens_f*.json belum diisi di SENS_N")
    K = asv.load(*asv.KONF)
    utama = {"runs": K["runs"], "seeds_ctx": K["seeds_ctx"]}
    res = {"spec": "9.25", "git_head": kf.git("rev-parse", "HEAD"),
           "python": platform.python_version(),
           "input_sha16": {asv.KONF[0]: asv.KONF[1],
                           **{f"sens_{f}.json": h for f, h in SENS_N.items()}},
           "titik": {"utama_N21_K5": blok(utama, KONF_RAW, "keduanya", 21, 5)}}
    if res["titik"]["utama_N21_K5"]["unggul_n"] != asv.UTAMA_N_918:
        raise SystemExit("BERHENTI: hitung ulang utama != 9.18")
    for f, (seri, n, k) in SERI.items():
        S = asv.load(f"sens_{f}.json", SENS_N[f])
        if int(S["params"]["k"]) != k or int(S["params"]["sched"]["n_clients"]) != n:
            raise SystemExit(f"BERHENTI: params {f} tidak sesuai SERI")
        res["titik"][f] = blok(asv.merge(K, S), os.path.join(sv.RAW_ROOT, f), seri, n, k, S["params"])

    text = json.dumps(res, ensure_ascii=False, indent=1, default=kf._np)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)

    print(f"{'titik':14s}   N  K  unggul  overshoot  acc_akhir   Jain  tidak unggul atas")
    for f, t in res["titik"].items():
        d = t["deskriptif"]["fresco"]
        print(f"{f:14s} {t['N']:3d} {t['K']:2d}   {t['unggul_n']}/{len(UTAMA)}   {d['overshoot_median']*100:+7.1f}%"
              f"    {d['acc_final']:.4f}  {d['jain']:.3f}  {', '.join(t['tidak_unggul']) or '-'}")
    print(f"sha256 {OUT} {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()