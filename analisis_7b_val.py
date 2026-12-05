"""analisis_7b_val.py - SPEC 9.34: analisis anggaran, antrean, dan ablasi (9.19) pada konfirmasi_val.json.
analisis_7b.py dipakai TANPA perubahan; hanya nama berkas masuk/keluar, hash, dan folder mentah diganti.
Keluaran: analisis_7b_val.json."""
import os

import analisis_7b as a7

a7.IN_K, a7.SHA_K = "konfirmasi_val.json", "3c1cb1d5acff1779"
a7.IN_A, a7.SHA_A = "analisis_konfirmasi_val.json", "4dcc65f5ecf9da25"
a7.OUT, a7.RAW_DIR = "analisis_7b_val.json", "konfirmasi_val_raw"

if __name__ == "__main__":
    if os.path.exists(a7.OUT):
        raise SystemExit(f"BERHENTI: {a7.OUT} sudah ada (tidak ditimpa).")
    a7.main()
