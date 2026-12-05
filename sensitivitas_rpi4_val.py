"""sensitivitas_rpi4_val.py - SPEC 9.36 (komentar reviewer R1.7): sensitivitas terhadap daya bersih
Raspberry Pi 4 (room hub) yang diasumsikan 0,925 W. Energi yang DIALAMI room hub dikalikan 0,5 atau 2;
waktu dan latensi tidak berubah; server tetap memakai calibration.json (0,925 W), sehingga run menguji
keadaan ketika asumsi daya meleset. Memakai mekanisme biaya_nyata (cost_scale) di sensitivitas.py
TANPA mengubah berkas itu, dengan config 9.34 lewat sensitivitas_val.pasang().
Pemakaian: py sensitivitas_rpi4_val.py <faktor>; urutan: b_repro_8b, g_rpi4_P0.5, g_rpi4_P2.0."""
import sys

import sensitivitas as sv
import sensitivitas_val as svv


def skala(room_hub_energi):
    satu = {"energi": 1.0, "waktu": 1.0, "latensi": 1.0}
    return {"wearable": dict(satu), "caregiver_pc": dict(satu),
            "room_hub": {"energi": float(room_hub_energi), "waktu": 1.0, "latensi": 1.0}}


FAKTOR_936 = {
    "b_repro_8b": {"methods": ["fresco", "random_selection", "rpow_d10"]},   # gerbang reproduksi 9.24d
    "g_rpi4_P0.5": {"methods": sv.ALL, "cost_scale": skala(0.5)},
    "g_rpi4_P2.0": {"methods": sv.ALL, "cost_scale": skala(2.0)},
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in FAKTOR_936:
        raise SystemExit(f"pemakaian: py sensitivitas_rpi4_val.py <{'|'.join(FAKTOR_936)}>")
    sv.FACTORS.update(FAKTOR_936)
    svv.pasang()
    sv.main(sys.argv[1])
