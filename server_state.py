"""Tahap 3c - pengetahuan server (SPEC 0.4 bagian 4).

Batas informasi. Server hanya menerima:
  (1) saat pendaftaran: kelas tiap client -> e_c, cv_c dari kalibrasi;
  (2) heartbeat n_i(t) dari client terjangkau;
  (3) dari peserta ronde: energi, latensi, ell, n yang dilatih.
Modul ini sengaja tidak mengimpor ground truth (diuji di test_server_state).
"""
from __future__ import annotations

import numpy as np

HEARTBEAT_PAYLOAD_BYTES = 8   # [ASUMSI] satu int64 n_i(t); header transport tidak dihitung


def _rank01(x) -> np.ndarray:
    """Peringkat naik / m dalam (0, 1], seri dirata-rata."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    avg = np.cumsum(cnt) - (cnt - 1) / 2.0
    return avg[inv] / x.size


class ServerState:
    def __init__(self, e_nominal, cv, epochs: int,
                 prior_sigma_phi: float = 0.05, alpha: float = 1 / 8):
        self.e_nom = np.asarray(e_nominal, dtype=np.float64)
        cv = np.asarray(cv, dtype=np.float64)
        if self.e_nom.shape != cv.shape:
            raise ValueError("e_nominal dan cv harus sepanjang N")
        if prior_sigma_phi <= 0:
            raise ValueError("prior_sigma_phi harus > 0")
        N = self.e_nom.size
        self.E, self.alpha = int(epochs), float(alpha)
        self.s2 = np.maximum(np.log1p(cv ** 2), 1e-12)        # varians log eps per client
        self.prec0 = 1.0 / prior_sigma_phi ** 2
        self.mu0 = -0.5 * prior_sigma_phi ** 2                # E[log phi] bila E[phi] = 1

        self.n_known = np.full(N, -1, dtype=np.int64)
        self.n_known_t = np.full(N, -1, dtype=np.int64)
        self.tau = np.full(N, -1, dtype=np.int64)
        self.n_at_tau = np.zeros(N, dtype=np.int64)
        self.k = np.zeros(N, dtype=np.int64)
        self.sum_r = np.zeros(N)
        self.sum_y = np.zeros(N)
        self.last_energy = np.full(N, np.nan)
        self.last_latency = np.full(N, np.nan)
        self.srtt = np.full(N, np.nan)
        self.ell = np.full(N, np.nan)
        self.hb_msgs = 0
        self.hb_bytes = 0

    # ---- masukan ----------------------------------------------------------
    def heartbeat(self, t: int, reported, n_values) -> None:
        rep = np.asarray(reported, dtype=bool)
        values = np.asarray(n_values, dtype=np.int64)

        if rep.shape != self.n_known.shape or values.shape != self.n_known.shape:
            raise ValueError("reported dan n_values harus sepanjang N")
        if t < 0:
            raise ValueError("t harus >= 0")
        if np.any(values[rep] < 0):
            raise ValueError("jumlah sampel heartbeat tidak boleh negatif")

        # Terima pembaruan hanya jika tidak lebih lama dari data yang sudah ada.
        accept = rep & (t >= self.n_known_t)

        self.n_known[accept] = values[accept]
        self.n_known_t[accept] = t

        # Semua pesan yang diterima tetap dihitung sebagai overhead.
        c = int(rep.sum())
        self.hb_msgs += c
        self.hb_bytes += c * HEARTBEAT_PAYLOAD_BYTES

    def observe(self, t: int, i: int, n_trained: int, energy_j: float,
               latency_ms: float, ell: float = np.nan) -> None:
        if not (0 <= i < self.e_nom.size):
            raise ValueError(f"indeks client tidak valid: {i}")
        if t < 1:
            raise ValueError("ronde observasi harus >= 1")
        if n_trained <= 0:
            raise ValueError("n_trained harus > 0")
        if not (np.isfinite(energy_j) and energy_j > 0):
            raise ValueError("energi harus positif dan finite")
        if not (np.isfinite(latency_ms) and latency_ms >= 0):
            raise ValueError("latensi harus finite dan >= 0")

        r = energy_j / (self.e_nom[i] * n_trained * self.E)
        if not (np.isfinite(r) and r > 0):
            raise ValueError(f"rasio energi tidak valid untuk client {i}: {r}")

        # Semua observasi energi valid berkontribusi pada estimator.
        self.k[i] += 1
        self.sum_r[i] += r
        self.sum_y[i] += np.log(r) + 0.5 * self.s2[i]

        # Riwayat jumlah sampel diperbarui hanya jika observasi
        # tidak lebih lama daripada informasi jumlah sampel yang ada.
        if t >= self.n_known_t[i]:
            self.n_known[i] = n_trained
            self.n_known_t[i] = t

        # Riwayat partisipasi, energi terakhir, dan latensi terakhir
        # hanya diperbarui jika observasi tidak lebih lama daripada
        # ronde partisipasi terakhir yang tercatat.
        if t >= self.tau[i]:
             self.last_energy[i] = energy_j
             self.last_latency[i] = latency_ms

             self.srtt[i] = (
                 latency_ms if np.isnan(self.srtt[i])
                 else (1 - self.alpha) * self.srtt[i]
                      + self.alpha * latency_ms
             )

             self.ell[i] = ell
             self.tau[i] = t
             self.n_at_tau[i] = n_trained

    # ---- turunan ----------------------------------------------------------
    def age(self, t: int) -> np.ndarray:
        return np.where(self.tau >= 0, t - self.tau, np.inf)

    def delta_n(self) -> np.ndarray:
        return np.where(self.tau >= 0, self.n_known - self.n_at_tau, self.n_known)

    def energy_estimates(self) -> dict:
        n = np.where(self.n_known >= 0, self.n_known, np.nan).astype(np.float64)
        base = self.e_nom * n * self.E
        rho_ratio = np.where(self.k > 0, self.sum_r / np.maximum(self.k, 1), 1.0)
        post_prec = self.prec0 + self.k / self.s2
        m = (self.mu0 * self.prec0 + self.sum_y / self.s2) / post_prec
        rho_shrink = np.exp(m + 0.5 / post_prec)               # E[phi | data], = 1 saat k = 0
        return {"nominal": base, "ratio": rho_ratio * base, "shrink": rho_shrink * base,
                "last": self.last_energy.copy(),
                "rho_ratio": rho_ratio, "rho_shrink": rho_shrink}

    def latency_estimates(self) -> dict:
        return {"ewma": self.srtt.copy(), "last": self.last_latency.copy()}

    def utility(self, eligible, variant: str = "V1", clip_q: float = 95.0) -> np.ndarray:
        """NaN untuk client tidak layak atau belum punya ell (SPEC 4.6)."""
        el = np.asarray(eligible, dtype=bool) & np.isfinite(self.ell)
        U = np.full(self.e_nom.size, np.nan)
        if not el.any():
            return U
        if variant == "V1":
            u = _rank01(self.delta_n()[el]) * _rank01(self.ell[el])
        elif variant == "V2":
            u = self.n_known[el].astype(np.float64) * self.ell[el]
        else:
            raise ValueError("variant harus V1 atau V2")
        U[el] = np.minimum(u, np.percentile(u, clip_q))
        return U