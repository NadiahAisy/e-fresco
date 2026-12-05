"""sensitivitas_val.py - SPEC 9.35: faktor sensitivitas 9.20 dijalankan ulang dengan config 9.34
(fresco_config_val.json, V=0.3) dan acuan konfirmasi_val.json. Kode sensitivitas.py dipakai TANPA
perubahan; hanya nama berkas masuk/keluar dan pemuat config yang diganti. Keluaran: sens_val_<faktor>.json
dan sensitivitas_val_raw/<faktor>/. sens_*.json dan sensitivitas_raw_rilis/ tidak disentuh.
Pemakaian: py sensitivitas_val.py <faktor> | --daftar   (b_repro wajib lebih dulu dan lolos)."""
import sys

import konfirmasi as kf
import konfirmasi_val as kv
import sensitivitas as sv

KONF_VAL, KONF_VAL_SHA16 = "konfirmasi_val.json", "3c1cb1d5acff1779"
CONFIG_VAL_SHA16 = "cf59da1a2514044d"


def pasang():
    sv.KONF, sv.KONF_SHA16 = KONF_VAL, KONF_VAL_SHA16
    sv.OUT_FMT, sv.RAW_ROOT = "sens_val_{}.json", "sensitivitas_val_raw"
    cfg, sha = kv.load_config()            # cek asal config dari tune_dev_val.json
    if sha != CONFIG_VAL_SHA16:
        raise SystemExit(f"BERHENTI: sha fresco_config_val.json {sha} != {CONFIG_VAL_SHA16}")
    kf.load_config = lambda: dict(cfg)
    kf.CONFIG_SHA16 = CONFIG_VAL_SHA16
    print(f"config 9.34: V={cfg['V']} gamma={cfg['gamma']} n_min={cfg['n_min']}  acuan {KONF_VAL}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("pemakaian: py sensitivitas_val.py <faktor> | --daftar")
    if sys.argv[1] == "--daftar":
        for n in sv.ORDER:
            print(n, sv.FACTORS[n])
    else:
        pasang()
        sv.main(sys.argv[1])
