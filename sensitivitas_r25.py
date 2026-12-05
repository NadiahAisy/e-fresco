"""sensitivitas_r25.py - SPEC 9.39(b), R2.5: ablasi antrean (fresco_tanpa_Z, fresco_Z_frek) pada anggaran
0,6x dan 1,0x, masing-masing SEKALI, seed 2000-2029. Mesin sensitivitas.py TANPA perubahan, pemasangan 9.35
(config 9.34, acuan konfirmasi_val.json). Keluaran: sens_val_r25_<kondisi>.json, sensitivitas_val_raw/r25_<kondisi>/.
Pemakaian: py sensitivitas_r25.py <kondisi> | --daftar"""
import sys

import sensitivitas as sv
import sensitivitas_val as svv

ABL = ["fresco_tanpa_Z", "fresco_Z_frek"]
KONDISI = {"r25_E0.6_abl": {"methods": ABL, "e_scale": 0.6 / 0.8},
           "r25_E1.0_abl": {"methods": ABL, "e_scale": 1.0 / 0.8}}

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("pemakaian: py sensitivitas_r25.py <kondisi> | --daftar")
    if sys.argv[1] == "--daftar":
        for n, s in KONDISI.items():
            print(n, s)
    elif sys.argv[1] not in KONDISI:
        raise SystemExit(f"BERHENTI: kondisi tidak dikenal: {sys.argv[1]}")
    else:
        for k in KONDISI:
            if k in sv.FACTORS:
                raise SystemExit(f"BERHENTI: {k} sudah ada di sensitivitas.FACTORS")
            sv.FACTORS[k] = dict(KONDISI[k])
        sv.ORDER = list(sv.FACTORS)
        svv.pasang()
        sv.main(sys.argv[1])
