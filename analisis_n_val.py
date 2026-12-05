"""analisis_n_val.py - SPEC 9.35: analisis variasi jumlah klien N (9.25) dengan hasil 9.34/9.35.
Fungsi blok/deskriptif dari analisis_n.py dan judge_block/merge dari analisis_sensitivitas.py dipakai
TANPA perubahan. Masukan: konfirmasi_val.json + sens_val_f*.json. Keluaran: analisis_n_val.json."""
import hashlib
import json
import os
import platform

import analisis_n as anN
import analisis_sensitivitas as asv
import konfirmasi as kf
from konfirmasi import UTAMA

KONF_VAL = ("konfirmasi_val.json", "3c1cb1d5acff1779")
KONF_RAW, SENS_RAW = "konfirmasi_val_raw", "sensitivitas_val_raw"
OUT = "analisis_n_val.json"
UTAMA_N_934 = 5          # hasil analisis_val.py (9.34): unggul atas 5/8


def sha16_lf(path):
    return hashlib.sha256(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def main():
    if kf.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada (tidak ditimpa).")
    K = asv.load(*KONF_VAL)
    utama = {"runs": K["runs"], "seeds_ctx": K["seeds_ctx"]}
    res = {"spec": "9.35 (analisis 9.25)", "git_head": kf.git("rev-parse", "HEAD"),
           "python": platform.python_version(), "input_sha16": {KONF_VAL[0]: KONF_VAL[1]},
           "titik": {"utama_N21_K5": anN.blok(utama, KONF_RAW, "keduanya", 21, 5)}}
    if res["titik"]["utama_N21_K5"]["unggul_n"] != UTAMA_N_934:
        raise SystemExit("BERHENTI: hitung ulang utama != 9.34 (5/8)")
    for f, (seri, n, k) in anN.SERI.items():
        p = f"sens_val_{f}.json"
        h = sha16_lf(p)
        S = asv.load(p, h)
        if int(S["params"]["k"]) != k or int(S["params"]["sched"]["n_clients"]) != n:
            raise SystemExit(f"BERHENTI: params {f} tidak sesuai SERI")
        res["input_sha16"][p] = h
        res["titik"][f] = anN.blok(asv.merge(K, S), os.path.join(SENS_RAW, f), seri, n, k, S["params"])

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
