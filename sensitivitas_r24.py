"""sensitivitas_r24.py - SPEC 9.38(b2), R2.4: empat kondisi baru, masing-masing SEKALI, seed 2000-2029.
Mesin sensitivitas.py dipakai TANPA perubahan, dengan pemasangan 9.35 (sensitivitas_val.pasang: config
9.34 V=0.3, acuan konfirmasi_val.json). Metode: semua metode konfirmasi_val.json ditambah tiga pembanding
9.37 (oldest_energy, wics, eacs_fl; V EACS-FL dari tune_eacs_val.json). e_bar dan a_bar tetap.
Keluaran: sens_val_r24_<kondisi>.json dan sensitivitas_val_raw/r24_<kondisi>/. Berkas lama tidak disentuh.
Pemakaian: py sensitivitas_r24.py <kondisi> | --daftar"""
import hashlib
import json
import sys

import baselines_r22 as b2
import sensitivitas as sv
import sensitivitas_val as svv

TUNE, TUNE_SHA16 = "tune_eacs_val.json", "c227984ab8ca1b61"
R22 = ["oldest_energy", "wics", "eacs_fl"]
KONDISI = {
    "r24_pion_tinggi": {"pi_on_range": [0.6, 0.9]},
    "r24_hb_0.8":      {"report_prob": 0.8},
    "r24_k4":          {"k_per_on_round": 4},
    "r24_campuran":    {"mode_share": {"sed": 0.60, "low": 0.20, "dyn": 0.20}},
}


def sha16(path):
    return hashlib.sha256(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16]


def pasang_r24(name):
    svv.pasang()                                   # config 9.34 + konfirmasi_val.json + nama keluaran sens_val_*
    if sha16(TUNE) != TUNE_SHA16:
        raise SystemExit(f"BERHENTI: sha {TUNE} {sha16(TUNE)} != {TUNE_SHA16}")
    V = float(json.load(open(TUNE, encoding="utf-8"))["chosen"]["V"])
    K = json.load(open(sv.KONF, encoding="utf-8"))
    for k in KONDISI:
        if k in sv.FACTORS:
            raise SystemExit(f"BERHENTI: {k} sudah ada di sensitivitas.FACTORS")
    methods = list(K["methods"]) + [m for m in R22 if m not in K["methods"]]
    for k, sched in KONDISI.items():
        sv.FACTORS[k] = {"methods": methods, "sched": dict(sched)}
    sv.ORDER = list(sv.FACTORS)

    asli = sv.make_factories

    def make_factories(cal, traces, cfg, prm):
        f = asli(cal, traces, cfg, prm)
        f.update(b2.factories_r22(prm["e_bar"], V))
        return f
    sv.make_factories = make_factories
    print(f"kondisi {name}: sched {KONDISI[name]}  V EACS-FL {V}  metode {len(methods)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("pemakaian: py sensitivitas_r24.py <kondisi> | --daftar")
    if sys.argv[1] == "--daftar":
        for n, s in KONDISI.items():
            print(n, s)
    elif sys.argv[1] not in KONDISI:
        raise SystemExit(f"BERHENTI: kondisi tidak dikenal: {sys.argv[1]}")
    else:
        pasang_r24(sys.argv[1])
        sv.main(sys.argv[1])
