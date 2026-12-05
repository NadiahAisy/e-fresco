"""baselines_r22.py - SPEC 9.37: pembanding tambahan untuk komentar reviewer R2.2.
oldest_energy (kontrol), wics (Xu dkk. 2024, diadaptasi), eacs_fl (Maciel dkk. 2024, diadaptasi).
baselines.py tidak diubah. Semua selektor hanya membaca ServerView."""
import math

import numpy as np


def _est_energy(view, ids):
    return np.asarray(view.server.energy_estimates()["shrink"], dtype=float)[ids]


class OldestEnergy:
    """Kontrol: client eligible yang paling lama menunggu, selama estimasi energinya masih muat
    di sisa anggaran kumulatif R(t) = t e_bar - energi teramati sebelumnya."""
    uses_heartbeat, oracle, respects_k = True, False, True

    def __init__(self, e_bar):
        self.e_bar, self.name = float(e_bar), "oldest_energy"
        self.w, self.used = None, 0.0

    def select(self, view):
        if self.w is None:
            self.w = np.zeros(view.device_class.size, dtype=np.int64)
        elig = np.asarray(view.eligible, dtype=np.int64)
        rem = max(view.t * self.e_bar - self.used, 0.0)
        e = _est_energy(view, elig)
        order = np.lexsort((view.rng.random(elig.size), -self.w[elig]))
        picks, tot = [], 0.0
        for j in order:
            if len(picks) >= view.k:
                break
            if np.isfinite(e[j]) and tot + e[j] <= rem:
                picks.append(int(elig[j]))
                tot += float(e[j])
        self._log = {"rem_j": rem, "n_pick": len(picks)}
        return picks

    def after_round(self, view, sel, part):
        self.used += sum(p["energy_j"] for p in part)
        m = np.zeros(self.w.size, dtype=bool)
        m[np.asarray(sel, dtype=np.int64)] = True
        el = np.zeros(self.w.size, dtype=bool)
        el[np.asarray(view.eligible, dtype=np.int64)] = True
        self.w[el & ~m] += 1
        self.w[m] = 0

    def queues(self):
        return dict(getattr(self, "_log", {}))


class WICS:
    """Whittle-index client selection (Xu dkk. 2024), diadaptasi: payment = estimasi energi,
    bobot = porsi data heartbeat, anggaran per ronde = e_bar."""
    uses_heartbeat, oracle, respects_k = True, False, True

    def __init__(self, e_bar):
        self.e_bar, self.name = float(e_bar), "wics"
        self.age = None

    def select(self, view):
        if self.age is None:
            self.age = np.zeros(view.device_class.size, dtype=np.int64)
        elig = np.asarray(view.eligible, dtype=np.int64)
        n = np.asarray(view.server.n_known, dtype=float)
        tot_n = float(n[n > 0].sum()) or 1.0
        phi = np.clip(n[elig], 0.0, None) / tot_n
        p = _est_energy(view, elig)
        d = self.age[elig].astype(float)
        wi = np.where(np.isfinite(p) & (p > 0), (d + 1) * (d + 2) * phi / np.where(p > 0, p, 1.0), -np.inf)
        order = np.lexsort((view.rng.random(elig.size), -wi))
        picks, tot = [], 0.0
        for j in order:
            if len(picks) >= view.k or not np.isfinite(wi[j]):
                break
            if tot + p[j] <= self.e_bar:
                picks.append(int(elig[j]))
                tot += float(p[j])
        return picks

    def after_round(self, view, sel, part):
        m = np.zeros(self.age.size, dtype=bool)
        m[np.asarray(sel, dtype=np.int64)] = True
        self.age = np.where(m, 0, self.age + 1)


class EACSFL:
    """EACS-FL (Maciel dkk. 2024), diadaptasi ke satu model: antrean energi per client dengan jatah
    u = e_bar / N per ronde, indeks q = V D_hat + Lambda c_hat - sqrt((K+1) ln t / n_i), K terkecil."""
    uses_heartbeat, oracle, respects_k = True, False, True

    def __init__(self, e_bar, V=1.0, name="eacs_fl"):
        self.e_bar, self.V, self.name = float(e_bar), float(V), name
        self.N = None

    def _init(self, n):
        self.N = n
        self.u = self.e_bar / n
        self.lam = np.zeros(n)
        self.cnt = np.zeros(n, dtype=np.int64)
        self.d_sum = np.zeros(n)
        self.c_sum = np.zeros(n)

    def select(self, view):
        if self.N is None:
            self._init(view.device_class.size)
        elig = np.asarray(view.eligible, dtype=np.int64)
        K = view.k
        new = elig[self.cnt[elig] == 0]
        rnd = view.rng.random(elig.size)
        if new.size >= K:
            return [int(x) for x in new[np.argsort(rnd[self.cnt[elig] == 0])[:K]]]
        seen = self.cnt > 0
        d_bar = np.where(seen, self.d_sum / np.maximum(self.cnt, 1), np.nan)
        med = float(np.nanmedian(d_bar)) if np.any(seen) else 1.0
        med = med if med > 0 else 1.0
        old = elig[self.cnt[elig] > 0]
        t = max(view.t, 2)
        q = (self.V * d_bar[old] / med + self.lam[old] * (self.c_sum[old] / self.cnt[old] / self.u)
             - np.sqrt((K + 1) * math.log(t) / self.cnt[old]))
        r_old = rnd[self.cnt[elig] > 0]
        picks = [int(x) for x in new] + [int(old[j]) for j in np.lexsort((r_old, q))[:K - new.size]]
        return picks

    def after_round(self, view, sel, part):
        if self.N is None:
            self._init(view.device_class.size)
        used = np.zeros(self.N)
        for p in part:
            i = p["i"]
            self.cnt[i] += 1
            self.d_sum[i] += p["train_time_s"] + p["latency_ms"] / 1000.0
            self.c_sum[i] += p["energy_j"]
            used[i] = p["energy_j"] / self.u
        self.lam = np.maximum(self.lam + used - 1.0, 0.0)

    def queues(self):
        return {"Lambda_mean": float(self.lam.mean()) if self.N else 0.0}


def factories_r22(e_bar, V_eacs):
    return {"oldest_energy": lambda: OldestEnergy(e_bar),
            "wics": lambda: WICS(e_bar),
            "eacs_fl": lambda: EACSFL(e_bar, V=V_eacs)}
