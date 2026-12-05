"""cek_r24_emin.py - baca-saja: kelayakan anggaran pada empat kondisi R2.4. Memakai aturan yang sudah ada
(sensitivitas.derive_params -> param_fresco.e_min, seed dev, sigma 0,05, K = 5) untuk menghitung E_min_j,
yaitu energi minimum per ronde, dan membandingkannya dengan e_bar terkunci (9.34). Tidak menulis berkas."""
import numpy as np

import konfirmasi as kf
import sensitivitas as sv
import sensitivitas_r24 as s24

E_BAR = 0.01842012157536325


def main():
    y, subj, cal = kf.load_inputs(kf.DATA, kf.CALIB)
    y = np.asarray(y, dtype=np.int64)
    traces = kf.load_latency_traces(cal, kf.merged_config())
    print(f"e_bar terkunci = {E_BAR:.5f} J")
    print("kondisi            E_min_j    E_min/e_bar   layak (E_min < e_bar)   E_rot_j")
    for name, sched in [("utama", {})] + list(s24.KONDISI.items()):
        d = sv.derive_params(sv.DEFAULT_K, y, subj, cal, traces, sched=sched)
        print(f"{name:18s} {d['E_min_j']:.5f}   {d['E_min_j'] / E_BAR:8.3f}      {str(d['E_min_j'] < E_BAR):5s}"
              f"                {d['E_rot_j']:.5f}")


if __name__ == "__main__":
    main()
