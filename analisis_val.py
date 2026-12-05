"""analisis_val.py - SPEC 9.34: uji yang SAMA dengan analisis.py (5.2 / 9.17) pada konfirmasi_val.json.
Semua fungsi dan pengaturan diambil dari analisis.py tanpa perubahan; hanya nama berkas masuk/keluar."""
import hashlib
import os

import analisis as an

IN, OUT, SHA16 = "konfirmasi_val.json", "analisis_konfirmasi_val.json", "3c1cb1d5acff1779"

if __name__ == "__main__":
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada (tidak ditimpa).")
    sha = hashlib.sha256(open(IN, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:16]
    if sha != SHA16:
        raise SystemExit(f"BERHENTI: sha256 {IN} {sha} != {SHA16}")
    an.IN, an.OUT = IN, OUT
    print("ANALISIS 9.34: konfirmasi_val.json (config V=0.3 dari penyetelan data validasi)")
    an.main()
