"""analisis_sensitivitas_val.py - SPEC 9.35/9.36: analisis faktor sensitivitas (9.20f) pada hasil
sens_val_*.json dengan acuan konfirmasi_val.json. Fungsi load/merge/judge_block/fresco_budget dari
analisis_sensitivitas.py dipakai TANPA perubahan. Juga memeriksa (9.35) bahwa hash run non-FRESCO
setiap faktor sama dengan sens_<faktor>.json lama. Keluaran: analisis_sensitivitas_val.json."""
import hashlib
import json
import os
import platform

import analisis_sensitivitas as asv
import konfirmasi as kf
from konfirmasi import UTAMA

KONF_VAL = ("konfirmasi_val.json", "3c1cb1d5acff1779")
OUT = "analisis_sensitivitas_val.json"
UTAMA_N_934 = 5
FAMILY = dict(asv.FAMILY)
FAMILY.update({"g_rpi4_P0.5": UTAMA, "g_rpi4_P2.0": UTAMA})       # 9.36, bila sudah dijalankan
SEMUA = list(FAMILY) + ["f1_N10_K2", "f1_N15_K4", "f2_N10_K5", "f2_N15_K5"]


def sha16(path):
    return asv.sha16_lf(open(path, "rb").read())


def main():
    if kf.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada (tidak ditimpa).")
    K = asv.load(*KONF_VAL)
    b = asv.load("sens_val_b_repro.json", sha16("sens_val_b_repro.json"))
    if not b["extra"]["repro"]["ok"]:
        raise SystemExit("BERHENTI: b_repro (9.35) tidak lolos")
    base = asv.judge_block({"runs": K["runs"], "seeds_ctx": K["seeds_ctx"]}, UTAMA)
    if base["unggul_n"] != UTAMA_N_934:
        raise SystemExit(f"BERHENTI: hitung ulang utama {base['unggul_n']} != 9.34 ({UTAMA_N_934})")
    base["fresco_budget"] = asv.fresco_budget({"runs": K["runs"], "seeds_ctx": K["seeds_ctx"]})
    res = {"spec": "9.35/9.36 (analisis 9.20f)", "git_head": kf.git("rev-parse", "HEAD"),
           "python": platform.python_version(), "input_sha16": {KONF_VAL[0]: KONF_VAL[1]},
           "utama": base, "faktor": {}, "cek_hash_non_fresco": {}}
    for f, fam in FAMILY.items():
        p = f"sens_val_{f}.json"
        if not os.path.exists(p):
            print(f"  (lewati {f}: {p} belum ada)")
            continue
        h = sha16(p)
        S = asv.load(p, h)
        res["input_sha16"][p] = h
        blk = asv.judge_block(asv.merge(K, S), fam)
        blk.update({"params": S["params"], "extra": S["extra"], "fresco_budget": asv.fresco_budget(asv.merge(K, S))})
        res["faktor"][f] = blk
    for f in SEMUA:                       # pemeriksaan 9.35: non-FRESCO identik dengan run lama
        pv, po = f"sens_val_{f}.json", f"sens_{f}.json"
        if not (os.path.exists(pv) and os.path.exists(po)):
            continue
        V, O = json.load(open(pv, encoding="utf-8")), json.load(open(po, encoding="utf-8"))
        cek = {m: int(sum(a["hash"] == c["hash"] for a, c in zip(V["runs"][m], O["runs"][m])))
               for m in V["runs"] if not kf.is_fresco(m) and m in O["runs"]}
        res["cek_hash_non_fresco"][f] = cek
    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"{'faktor':16s} unggul  FRESCO r med  q_T med  acc akhir  tidak unggul atas")
    for f, blk in [("UTAMA (9.34)", base)] + list(res["faktor"].items()):
        fb = blk["fresco_budget"]
        print(f"{f:16s} {blk['unggul_n']:2d}/{blk['family_size']:<2d}  {fb['r_median'] * 100:+7.1f}%    "
              f"{fb['q_T_median']:6.3f}   {fb['acc_final_median']:.4f}   {', '.join(blk['tidak_unggul']) or '-'}")
    print("cek hash non-FRESCO (jumlah seed sama, dari 30):")
    for f, cek in res["cek_hash_non_fresco"].items():
        beda = {m: n for m, n in cek.items() if n != len(kf.SEEDS)}
        print(f"  {f:16s} {'semua 30/30' if not beda else 'BEDA ' + json.dumps(beda)}")
    print(f"sha256 {OUT} {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
