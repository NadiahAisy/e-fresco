"""Uji tambahan PASCA-HASIL (SPEC 9.31): E-FRESCO vs no_selection, keluarga Holm tersendiri.
Prosedur = uji utama (analisis.evaluate, SETTINGS['utama']). Tidak mengubah T1-T5 / gambar."""
import json, hashlib
import analisis as an
import buat_gambar as bg
import konfirmasi as kf

SRC, SHA = "konfirmasi.json", "c5a73e3fb65c929e"
OUT = "uji_no_selection.json"

raw = open(SRC, "rb").read()
if bg.sha16_lf(raw) != SHA:
    raise SystemExit(f"BERHENTI: hash {SRC} != {SHA}")
if kf.git("status", "--porcelain", "--untracked-files=no"):
    raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
K = json.loads(raw)
if "no_selection" not in K["runs"]:
    raise SystemExit("BERHENTI: no_selection tidak ada di konfirmasi.json")

rho, smooth, bscale, delta, akey = an.SETTINGS["utama"]

def jalan(against):
    return an.evaluate(K, rho, smooth, bscale, delta, akey, list(against))

# 1) Cek ulang: uji utama 8 pembanding harus sama dengan T1
utama = jalan(kf.UTAMA)
# 2) Uji tambahan: no_selection saja (Holm atas 2 uji utama + 2 uji pendukung)
ns = jalan(["no_selection"])

def ringkas(res):
    return json.loads(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))

out = {"spec": "9.31 (pasca-hasil)", "git_head": kf.git("rev-parse", "HEAD"),
       "input": {SRC: SHA}, "settings_utama": [rho, smooth, bscale, delta, akey],
       "cek_utama": ringkas(utama), "no_selection": ringkas(ns)}
text = json.dumps(out, ensure_ascii=False, indent=1)
open(OUT, "w", encoding="utf-8", newline="\n").write(text)
print(json.dumps(out["no_selection"], ensure_ascii=False, indent=1)[:4000])
print("----- cek utama (bandingkan p_Holm dengan T1) -----")
print(json.dumps(out["cek_utama"], ensure_ascii=False)[:3000])
print("sha256", OUT, hashlib.sha256(text.encode("utf-8")).hexdigest()[:16])