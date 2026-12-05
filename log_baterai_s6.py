"""log_baterai_s6.py - SPEC 9.28/9.29a: pencatat baterai ponsel untuk validasi perangkat S6.
Kolom dan perhitungan sama dengan log_baterai.py (kalibrasi): termux-battery-status tiap 2 s,
daya = |arus| x tegangan / 1e9. Berjalan sampai dihentikan (Ctrl+C).
Jalankan di Termux biasa (bukan proot), charger DICABUT sebelum mulai."""
import csv
import json
import subprocess
import time
from datetime import datetime

INTERVAL_DETIK = 2
NAMA_FILE = f"baterai_s6_{datetime.now():%Y%m%d_%H%M%S}.csv"
KOLOM = ["timestamp", "percentage", "voltage_mV", "current_uA", "current_average_uA",
         "temperature_C", "plugged", "status", "power_battery_W", "power_average_W"]


def daya(arus, tegangan):
    if arus is None or tegangan is None:
        return None
    return abs(float(arus)) * float(tegangan) / 1e9


def main():
    print("Pencatatan baterai S6 dimulai (Ctrl+C untuk berhenti). File:", NAMA_FILE, flush=True)
    n, gagal = 0, 0
    with open(NAMA_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KOLOM)
        w.writeheader()
        berikut = time.monotonic()
        try:
            while True:
                try:
                    h = subprocess.run(["termux-battery-status"], capture_output=True, text=True,
                                       timeout=10, check=True)
                    d = json.loads(h.stdout)
                    v, i, ia = d.get("voltage"), d.get("current"), d.get("current_average")
                    w.writerow({"timestamp": datetime.now().isoformat(timespec="seconds"),
                                "percentage": d.get("percentage"), "voltage_mV": v,
                                "current_uA": i, "current_average_uA": ia,
                                "temperature_C": d.get("temperature"), "plugged": d.get("plugged"),
                                "status": d.get("status"), "power_battery_W": daya(i, v),
                                "power_average_W": daya(ia, v)})
                    f.flush()
                    n += 1
                    if d.get("plugged") != "UNPLUGGED":
                        print("PERINGATAN: ponsel sedang dicas; log ini akan ditolak analisis", flush=True)
                    if n % 30 == 0:
                        print(f"{datetime.now():%H:%M:%S} sampel {n}", flush=True)
                except Exception as e:
                    gagal += 1
                    print("gagal membaca baterai:", e, flush=True)
                berikut += INTERVAL_DETIK
                time.sleep(max(0.0, berikut - time.monotonic()))
        except KeyboardInterrupt:
            pass
    print(f"Selesai: {n} sampel, {gagal} gagal, file {NAMA_FILE}")


if __name__ == "__main__":
    main()
