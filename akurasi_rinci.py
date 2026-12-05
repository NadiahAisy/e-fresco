"""akurasi_rinci.py - SPEC 9.38(b1), R2.4: akurasi akhir per kelas aktivitas dan per subjek/client
dari berkas mentah yang sudah ada (tanpa run baru). Keluaran: akurasi_rinci.json.
Pakai:  py akurasi_rinci.py --cek   (hanya cetak struktur ronde terakhir, tidak menulis apa pun)
        py akurasi_rinci.py         (hitung dan tulis akurasi_rinci.json)"""
import gzip
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

OUT = "akurasi_rinci.json"
BOOT_KEY = 9382
LABELS = os.path.join("data", "UCI HAR Dataset", "activity_labels.txt")
SUMBER = {
    "utama": ("konfirmasi_val.json", "konfirmasi_val_raw",
              ["fresco", "fresco_tanpa_Z", "fresco_Z_frek", "random_selection", "energy_only_cs",
               "latency_only_cs", "fixed_weight_cs", "adaptive_weight", "rpow_d10", "oort", "yang_aou",
               "no_selection"]),
    "utama_r22": ("konfirmasi_r22.json", "konfirmasi_r22_raw", ["oldest_energy", "wics", "eacs_fl"]),
}


def load_raw(raw, m, seed):
    p = os.path.join(raw, f"{m}__{seed}.json.gz")
    r = json.loads(gzip.decompress(open(p, "rb").read()))
    return r.get("run", r), p


def cari_kunci(last):
    k_kelas = [k for k in last if "per_class" in k]
    k_subj = [k for k in last if "resident" in k or "per_subj" in k or "per_client" in k]
    return k_kelas, k_subj


def ke_vektor(x):
    """list -> array; dict {id: acc} -> (ids terurut, array)."""
    if isinstance(x, dict):
        ids = sorted(x, key=lambda s: int(s) if str(s).lstrip("-").isdigit() else str(s))
        return ids, np.array([np.nan if x[i] is None else float(x[i]) for i in ids])
    return list(range(len(x))), np.array([np.nan if v is None else float(v) for v in x])


def ci_median(v, key):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if not v.size:
        return None
    rng = np.random.default_rng([BOOT_KEY, key])
    b = np.median(v[rng.integers(0, v.size, size=(10000, v.size))], axis=1)
    return {"median": float(np.median(v)), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


def main():
    cek = "--cek" in sys.argv
    if not cek:
        if os.path.exists(OUT):
            raise SystemExit(f"BERHENTI: {OUT} sudah ada.")
        kotor = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        if kotor:
            raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit:\n" + kotor)
    J0 = json.load(open(SUMBER["utama"][0], encoding="utf-8"))
    seed0 = J0["runs"]["fresco"][0]["seed"]
    r0, p0 = load_raw(SUMBER["utama"][1], "fresco", seed0)
    last = r0["rounds"][-1]
    k_kelas, k_subj = cari_kunci(last)
    if cek:
        print(f"berkas {p0}; kunci ronde terakhir:")
        for k, v in last.items():
            d = f"list len {len(v)}" if isinstance(v, list) else (f"dict len {len(v)}" if isinstance(v, dict) else repr(v))
            print(f"  {k}: {d}")
        print(f"kandidat per kelas: {k_kelas}\nkandidat per subjek: {k_subj}")
        return
    if len(k_kelas) != 1 or len(k_subj) != 1:
        raise SystemExit(f"BERHENTI: kunci tidak tunggal. per kelas {k_kelas}, per subjek {k_subj}. Jalankan --cek.")
    KK, KS = k_kelas[0], k_subj[0]
    nama_akt = [ln.split()[1] for ln in open(LABELS, encoding="utf-8") if ln.strip()]
    print(f"kunci per kelas = {KK}, per subjek = {KS}; aktivitas = {nama_akt}")

    res = {"spec": "9.38b1", "kunci": [KK, KS], "aktivitas": nama_akt, "metode": {}}
    per_seed = {}
    for blok, (ring, raw, methods) in SUMBER.items():
        J = json.load(open(ring, encoding="utf-8"))
        for m in methods:
            rows = []
            for rec in J["runs"][m]:
                r, p = load_raw(raw, m, rec["seed"])
                if r["hash"] != rec["hash"]:
                    raise SystemExit(f"BERHENTI: hash {p} tidak cocok")
                L = r["rounds"][-1]
                _, kel = ke_vektor(L[KK])
                ids, sub = ke_vektor(L[KS])
                if len(kel) != len(nama_akt):
                    raise SystemExit(f"BERHENTI: {m} seed {rec['seed']}: {len(kel)} kelas, label {len(nama_akt)}")
                rows.append({"seed": rec["seed"], "akt": kel.tolist(), "subj_ids": [str(i) for i in ids],
                             "subj": sub.tolist(), "subj_min": float(np.nanmin(sub)),
                             "subj_p10": float(np.nanpercentile(sub, 10)),
                             "subj_median": float(np.nanmedian(sub)),
                             "subj_rentang": float(np.nanmax(sub) - np.nanmin(sub))})
            per_seed[m] = rows

    for j, (m, rows) in enumerate(per_seed.items()):
        akt = np.array([x["akt"] for x in rows])
        d = {"per_aktivitas": {a: ci_median(akt[:, i], 1000 * j + i) for i, a in enumerate(nama_akt)},
             "subjek": {k: ci_median([x[k] for x in rows], 1000 * j + 10 + i)
                        for i, k in enumerate(["subj_min", "subj_p10", "subj_median", "subj_rentang"])}}
        if m != "fresco":
            F = {x["seed"]: x for x in per_seed["fresco"]}
            dif = np.array([np.array(F[x["seed"]]["akt"]) - np.array(x["akt"]) for x in rows])
            d["selisih_fresco_minus_ini"] = {
                "per_aktivitas": {a: ci_median(dif[:, i], 1000 * j + 50 + i) for i, a in enumerate(nama_akt)},
                "subj_min": ci_median([F[x["seed"]]["subj_min"] - x["subj_min"] for x in rows], 1000 * j + 60)}
        res["metode"][m] = {"ringkas": d, "per_seed": rows}

    print(f"\nAKURASI AKHIR PER AKTIVITAS (%; median [CI95] atas {len(per_seed['fresco'])} seed)")
    print(f"{'metode':18s} " + " ".join(f"{a[:12]:>22s}" for a in nama_akt))
    for m, v in res["metode"].items():
        pa = v["ringkas"]["per_aktivitas"]
        print(f"{m:18s} " + " ".join(f"{100 * pa[a]['median']:5.1f} [{100 * pa[a]['ci95'][0]:5.1f},{100 * pa[a]['ci95'][1]:5.1f}]"
                                     for a in nama_akt))
    print("\nSELISIH E-FRESCO MINUS METODE (pp; median selisih berpasangan per seed [CI95])")
    for m, v in res["metode"].items():
        s = v["ringkas"].get("selisih_fresco_minus_ini")
        if s:
            print(f"{m:18s} " + " ".join(f"{100 * s['per_aktivitas'][a]['median']:+5.1f} [{100 * s['per_aktivitas'][a]['ci95'][0]:+5.1f},{100 * s['per_aktivitas'][a]['ci95'][1]:+5.1f}]"
                                         for a in nama_akt))
    print("\nAKURASI PER SUBJEK/CLIENT (%; median [CI95] atas seed): terendah | persentil-10 | median | rentang | selisih terendah (E-FRESCO minus)")
    for m, v in res["metode"].items():
        s = v["ringkas"]["subjek"]
        f = lambda k: f"{100 * s[k]['median']:5.1f} [{100 * s[k]['ci95'][0]:5.1f},{100 * s[k]['ci95'][1]:5.1f}]"
        dd = v["ringkas"].get("selisih_fresco_minus_ini", {}).get("subj_min")
        ds = f"{100 * dd['median']:+5.1f} [{100 * dd['ci95'][0]:+5.1f},{100 * dd['ci95'][1]:+5.1f}]" if dd else "-"
        print(f"{m:18s} {f('subj_min')} | {f('subj_p10')} | {f('subj_median')} | {f('subj_rentang')} | {ds}")

    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fo:
        fo.write(text)
    print(f"sha256 {OUT} {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
