"""rd_beban.py - beban berkelanjutan idle-beban-idle (SPEC 9.23 V2, V3, V5; 9.23a).

Mode:
  latih   train_local berulang (n baris, hiperparameter dari argumen)   - V2
  komm    POST /echo muatan seukuran parameter ke --target              - V3
  bungkus jalankan --perintah sebagai beban (mis. overhead_n.py, RPi 5) - V5
Energi diukur alat luar (HWiNFO, logger Termux) atau --pmic (RPi 5). Skrip ini mencatat
penanda waktu fase (time.time(), detik epoch) agar log dipotong sama dengan Tahap 1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import rd_klien as rk

ROOT = Path(__file__).resolve().parent
PMIC_RE = re.compile(r"^\s*(\S+)_([AV])\s+(?:current|volt)\(\d+\)=([0-9.]+)[AV]\s*$")


def parse_pmic(text):
    amp, volt = {}, {}
    for line in text.splitlines():
        m = PMIC_RE.match(line)
        if m:
            (amp if m.group(2) == "A" else volt)[m.group(1)] = float(m.group(3))
    common = sorted(set(amp) & set(volt))
    return float(sum(amp[k] * volt[k] for k in common)), len(common)


class PmicSampler(threading.Thread):
    def __init__(self, period=0.5):
        super().__init__(daemon=True)
        self.period, self.samples, self.stop_evt = period, [], threading.Event()

    def run(self):
        while not self.stop_evt.is_set():
            t = time.time()
            txt = subprocess.run(["vcgencmd", "pmic_read_adc"], capture_output=True,
                                 text=True).stdout
            w, n = parse_pmic(txt)
            self.samples.append([t, w, n])
            self.stop_evt.wait(max(0.0, self.period - (time.time() - t)))


def siapkan(a):
    from model import SoftmaxLinear
    if a.mode == "latih":
        import dataset
        X, y, *_ = dataset.load_uci_har(Path(a.data))
        rows = np.arange(a.n)
        Xn, yn = X[rows], np.asarray(y, dtype=np.int64)[rows]
        model = SoftmaxLinear(seed=0)
        p0 = rk.params_to_json(model.get_parameters())
        st = {"it": 0}

        def step():
            model.set_parameters(rk.params_from_json(p0))
            model.train_local(Xn, yn, epochs=a.epochs, batch_size=a.batch,
                              learning_rate=a.lr, seed=st["it"])
            st["it"] += 1

        def ringkas():
            return {"iterasi": st["it"], "n": a.n, "epochs": a.epochs, "batch": a.batch,
                    "lr": a.lr, "sampel_epoch": st["it"] * a.n * a.epochs}
        return step, ringkas
    if a.mode == "komm":
        payload = rk.params_to_json(SoftmaxLinear(seed=0).get_parameters())
        st = {"n": 0, "up": 0, "down": 0, "rtt": []}

        def step():
            _, rtt, up, dn = rk.post(a.target, "/echo", {"payload": payload})
            st["n"] += 1
            st["up"] += up
            st["down"] += dn
            st["rtt"].append(rtt)

        def ringkas():
            return {"permintaan": st["n"], "byte_naik": st["up"], "byte_turun": st["down"],
                    "rtt_median_ms": float(np.median(st["rtt"])) if st["rtt"] else None}
        return step, ringkas
    return None, None


def main():
    ap = argparse.ArgumentParser(description="beban idle-beban-idle Tahap 8")
    ap.add_argument("--mode", required=True, choices=["latih", "komm", "bungkus"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--idle", type=float, default=160.0)
    ap.add_argument("--durasi", type=float, default=600.0)
    ap.add_argument("--pmic", action="store_true")
    ap.add_argument("--out", default="rd_raw")
    ap.add_argument("--data")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--target")
    ap.add_argument("--perintah")
    a = ap.parse_args()
    need = {"latih": ["data", "epochs", "batch", "lr"], "komm": ["target"],
            "bungkus": ["perintah"]}[a.mode]
    kurang = [k for k in need if getattr(a, k) is None]
    if kurang:
        raise SystemExit(f"BERHENTI: mode {a.mode} butuh {kurang}")
    step, ringkas = siapkan(a)
    pm = PmicSampler() if a.pmic else None
    if pm:
        pm.start()
    fase = {"idle1_mulai": time.time()}
    time.sleep(a.idle)
    fase["beban_mulai"] = time.time()
    if a.mode == "bungkus":
        p = subprocess.run(shlex.split(a.perintah), cwd=ROOT, capture_output=True, text=True)
        hasil = {"perintah": a.perintah, "returncode": p.returncode,
                 "stdout_ekor": p.stdout[-2000:], "stderr_ekor": p.stderr[-2000:]}
    else:
        t_end = fase["beban_mulai"] + a.durasi
        while time.time() < t_end:
            step()
        hasil = ringkas()
    fase["beban_selesai"] = time.time()
    time.sleep(a.idle)
    fase["idle2_selesai"] = time.time()
    if pm:
        pm.stop_evt.set()
        pm.join()
    rec = {"mode": a.mode, "label": a.label, "args": vars(a), "fase": fase, "hasil": hasil,
           "core": rk.core_hashes(ROOT), "pmic": pm.samples if pm else None}
    out_dir = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"beban_{a.label}_{a.mode}_{datetime.now():%Y%m%d_%H%M%S}.json"
    blob = json.dumps(rec, default=rk._np, indent=1).encode("utf-8")
    out.write_bytes(blob)
    extra = ""
    if pm and pm.samples:
        s = np.asarray(pm.samples)
        idle = (s[:, 0] < fase["beban_mulai"]) | (s[:, 0] > fase["beban_selesai"])
        load = ~idle
        if idle.any() and load.any():
            extra = (f" pmic_idle={np.median(s[idle, 1]):.3f}W "
                     f"pmic_beban={np.median(s[load, 1]):.3f}W")
    print(f"RINGKAS: {a.mode} {a.label} beban={fase['beban_selesai'] - fase['beban_mulai']:.1f}s"
          f"{extra} berkas={out.name} sha={hashlib.sha256(blob).hexdigest()[:16]}")


if __name__ == "__main__":
    main()