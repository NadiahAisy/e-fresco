"""Tahap 3b - ground truth biaya (SPEC 0.4 bagian 3).

Satu-satunya modul yang mengubah z_phi/z_eps jadwal menjadi phi_i dan eps_i,t.
Server dan metode seleksi TIDAK boleh membaca objek CostModel; mereka hanya
menerima nilai teramati peserta lewat observe().
Energi komunikasi tidak dimodelkan (lingkup, SPEC 3).
"""
from __future__ import annotations

import numpy as np

from schedule import CLASS_NAMES

# Nilai SPEC 0.3 bagian 3, HANYA untuk memeriksa satuan saat memuat kalibrasi.
_SPEC_REF = {
    "wearable":     {"b": 1.467e-6, "e": 1.04e-6, "cv": 0.022},
    "room_hub":     {"b": 13.75e-6, "e": 12.7e-6, "cv": 0.005},
    "caregiver_pc": {"b": 1.572e-6, "e": 14.6e-6, "cv": 0.141},
}


def class_params(calibration: dict, rel_tol: float = 0.02) -> dict:
    """{kelas: {b, o, cv, e}} dari calibration.json v2 (satuan SI: s, J).
    Informasi kalibrasi kelas ini sah diketahui server (tahap pendaftaran)."""
    out = {}
    for c in CLASS_NAMES:
        d = calibration["classes"][c]
        comp = d["compute"]
        p = {
            "b": float(comp["sec_per_sample_epoch"]["est"]),
            "o": float(comp["overhead_s"]["est"]),
            "cv": float(comp["rep_cv_median"]),
            "e": float(d["energy_j_per_sample_epoch"]),
        }
        for k, ref in _SPEC_REF[c].items():
            tol = rel_tol * ref + (5e-4 if k == "cv" else 0.0)
            if abs(p[k] - ref) > tol:
                raise ValueError(f"{c}.{k} = {p[k]!r} tidak cocok dengan SPEC ({ref}); cek satuan")
        if p["o"] < 0:
            raise ValueError(f"{c}.overhead_s negatif ({p['o']}); putuskan aturannya, jangan dipotong diam-diam")
        out[c] = p
    return out


class CostModel:
    """Ground truth [T+1, N] untuk SEMUA (t, i), tidak bergantung seleksi."""

    def __init__(self, sc, calibration: dict, traces: dict, epochs: int,
                 sigma_phi: float = 0.05, phi_on_time: bool = True):
        if sigma_phi < 0:
            raise ValueError("sigma_phi harus >= 0")
        self.E = int(epochs)
        self.sigma_phi = float(sigma_phi)
        self.phi_on_time = bool(phi_on_time)
        self.params = class_params(calibration)

        cls = [CLASS_NAMES[c] for c in sc.device_class]
        b = np.array([self.params[c]["b"] for c in cls])
        o = np.array([self.params[c]["o"] for c in cls])
        e = np.array([self.params[c]["e"] for c in cls])
        cv = np.array([self.params[c]["cv"] for c in cls])
        s = np.sqrt(np.log1p(cv ** 2))

        sp = self.sigma_phi
        self.phi = np.exp(sp * sc.z_phi - 0.5 * sp ** 2)                       # [N], E[phi]=1
        self.eps = np.exp(s[None, :] * sc.z_eps - 0.5 * s[None, :] ** 2)       # [T+1, N], E[eps]=1
        nE = sc.n.astype(np.float64) * self.E

        self.energy_expected = e[None, :] * nE * self.phi[None, :]             # tanpa eps
        self.energy = self.energy_expected * self.eps
        tphi = self.phi if self.phi_on_time else np.ones_like(self.phi)
        self.train_time = (b[None, :] * nE + o[None, :]) * tphi[None, :] * self.eps

        T, N = sc.T, sc.N
        lat = np.full((T + 1, N), np.nan)
        for t in range(1, T + 1):
            for i in range(N):
                lat[t, i] = sc.latency_ms(i, t, traces)
        self.latency_ms = lat

        for a in (self.phi, self.eps, self.energy_expected, self.energy,
                  self.train_time, self.latency_ms):
            a.setflags(write=False)

    def observe(self, t: int, i: int) -> dict:
        """Yang dilaporkan peserta i pada ronde t (satu-satunya jalur ke server)."""
        if t < 1:
            raise ValueError("tidak ada pelatihan pada t = 0")
        return {"energy_j": float(self.energy[t, i]),
                "latency_ms": float(self.latency_ms[t, i]),
                "train_time_s": float(self.train_time[t, i])}

    def round_time_s(self, t: int, selected) -> float:
        sel = np.asarray(selected, dtype=np.int64)
        if sel.size == 0:
            return 0.0
        return float(np.max(self.train_time[t, sel] + self.latency_ms[t, sel] / 1000.0))

    def round_energy_j(self, t: int, selected) -> float:
        sel = np.asarray(selected, dtype=np.int64)
        return float(np.sum(self.energy[t, sel])) if sel.size else 0.0