"""baselines.py - pembanding Tahap 4 (SPEC 9.7, 9.7a). Metode lama dipanggil apa adanya."""
import json
import math

import numpy as np

import client_selection as cs
from cost_model import class_params
from schedule import CLASS_NAMES
from server_state import _rank01

LEGACY_SEED_STRIDE = 100003


class LegacyCS:
    """Pembungkus client_selection.select_clients (S6) untuk fl_loop."""
    uses_heartbeat = False
    oracle = False
    respects_k = True

    def __init__(self, method: str):
        if method not in cs.COST_METHODS:
            raise ValueError(f"bukan metode biaya lama: {method}")
        self.method = method
        self.name = method
        self.last_result = None

    def _energy(self, view):
        return np.asarray(view.server.energy_estimates()["last"], dtype=float)

    def _latency(self, view):
        return np.asarray(view.server.latency_estimates()["last"], dtype=float)

    def _profiles(self, view) -> dict:
        lat = self._latency(view)
        e = self._energy(view)
        part = np.isfinite(lat)                       # pernah berpartisipasi
        return {int(i) + 1: {cs.ENERGY_KEY: float(e[i]), cs.LATENCY_KEY: float(lat[i])}
                for i in np.flatnonzero(part)}

    @staticmethod
    def legacy_args(seed: int, t: int):
        s = int(seed) * LEGACY_SEED_STRIDE
        return (s - 1, 2) if t == 1 else (s, int(t))

    def select(self, view):
        n = view.device_class.size
        ids = list(range(1, n + 1))
        avail = [int(i) + 1 for i in view.eligible]
        seed_arg, rnd = self.legacy_args(view.seed, view.t)
        res = cs.select_clients(ids, self._profiles(view), view.k, self.method,
                                seed_arg, rnd, avail)
        self.last_result = res
        return [int(c) - 1 for c in res["selected_clients"]]


class FixedWeightHeartbeat(LegacyCS):
    """Kebijakan acuan penyetelan (tune_dev.py): fixed_weight_cs dengan energi profil = Ê
    susut dari heartbeat. Hanya dipakai untuk memilih V, gamma, n_min; bukan pembanding."""
    uses_heartbeat = True

    def __init__(self):
        super().__init__("fixed_weight_cs")
        self.name = "fixed_weight_cs_hb"

    def _energy(self, view):
        return np.asarray(view.server.energy_estimates()["shrink"], dtype=float)


class OracleFixedWeight(LegacyCS):
    """Orakel 9.7a: fixed_weight_cs dengan biaya sebenarnya ronde t (semua client layak)."""
    oracle = True

    def __init__(self):
        super().__init__("fixed_weight_cs")
        self.name = "oracle_fixed_weight"

    def _profiles(self, view) -> dict:
        t = view.t
        return {int(i) + 1: {cs.ENERGY_KEY: float(view.cost.energy[t, i]),
                             cs.LATENCY_KEY: float(view.cost.latency_ms[t, i])}
                for i in view.eligible}

class PowerOfChoiceRpowD:
    """rpow-d (Cho, Wang, Joshi, AISTATS'22; arXiv 2010.01243, Alg. 2), SPEC 9.7b."""
    uses_heartbeat = True
    oracle = False
    respects_k = True

    def __init__(self, d: int = 10, loss_avg: str = "last"):
        if loss_avg not in ("last", "mean"):
            raise ValueError("loss_avg harus 'last' atau 'mean'")
        self.d = int(d)
        self.loss_avg = loss_avg
        self.name = f"rpow_d{self.d}" if loss_avg == "last" else f"rpow_d{self.d}_rerata"
        self.a_tmp = None
        self._sum = None
        self._cnt = None

    def select(self, view):
        if self.a_tmp is None:
            self.a_tmp = np.full(view.device_class.size, np.inf)
        elig = view.eligible
        n_known = np.asarray(view.server.n_known, dtype=float)[elig]
        if np.any(n_known <= 0):
            raise RuntimeError("rpow-d: ukuran data heartbeat tidak tersedia")
        d = min(self.d, elig.size)
        cand = view.rng.choice(elig, size=d, replace=False, p=n_known / n_known.sum())
        vals = self.a_tmp[cand]
        order = np.lexsort((view.rng.random(d), -vals))   # terbesar dulu, seri acak
        return cand[order[:min(view.k, d)]].tolist()

    def after_round(self, view, sel, part):
        for p in part:
            if self.loss_avg == "last":
                self.a_tmp[p["i"]] = p["mean_epoch_loss"]
                continue
            if self._sum is None:
                self._sum = np.zeros(self.a_tmp.size, dtype=np.float64)
                self._cnt = np.zeros(self.a_tmp.size, dtype=np.int64)
            i = p["i"]
            self._sum[i] += p["mean_epoch_loss"]
            self._cnt[i] += 1
            self.a_tmp[i] = self._sum[i] / self._cnt[i]


class Oort:
    """Oort (Lai et al., OSDI'21), SPEC 9.7c: teks paper + kode resmi FedScale (7ec441c)."""
    uses_heartbeat = True
    oracle = False
    respects_k = True
    # teks paper
    EPS0, EPS_DECAY, EPS_MIN = 0.9, 0.98, 0.2
    ALPHA, CUTOFF, CLIP_Q, BL_LIMIT = 2.0, 0.95, 0.95, 10
    # kode resmi
    THETA0, PACER_STEP, PACER_DELTA, BL_MAX_FRAC, SAMPLE_WINDOW = 30.0, 20, 5.0, 0.3, 5.0

    def __init__(self, calibration: dict, traces: dict, epochs: int):
        p = class_params(calibration)
        self.b = {c: p[c]["b"] for c in p}
        self.o = {c: p[c]["o"] for c in p}
        self.lref = {c: float(np.median(np.concatenate(
            [np.asarray(v, dtype=float) for v in traces[c].values()]))) / 1000.0 for c in p}
        self.epochs = int(epochs)
        self.name = "oort"
        self.N = None

    def _init(self, n: int):
        self.N = n
        self.U = np.zeros(n)
        self.D = np.full(n, np.nan)
        self.L = np.zeros(n, dtype=np.int64)
        self.count = np.zeros(n, dtype=np.int64)
        self.theta, self.eps, self.T = self.THETA0, self.EPS0, np.inf
        self.hist, self.last_exploit_util = [], 0.0
        self._exploit_picks, self._log = [], {}

    # ---- komponen yang diuji terpisah
    @staticmethod
    def pacer_update(theta, last, cur, delta=5.0):
        if abs(cur - last) <= 0.1 * last:
            return min(100.0, theta + delta)
        if abs(cur - last) >= 5.0 * last:
            return max(delta, theta - delta)
        return theta

    @staticmethod
    def blacklist(count, limit=10, max_frac=0.3):
        order = sorted(range(len(count)), key=lambda i: (-count[i], i))
        bl = [i for i in order if count[i] > limit]
        return set(bl[:int(max_frac * len(count))])

    @staticmethod
    def cutoff_sample(idx, s, n, cutoff, rng):
        idx, s = np.asarray(idx), np.asarray(s, dtype=float)
        order = np.lexsort((idx, -s))
        thr = cutoff * s[order[n - 1]]
        pool = order[s[order] >= thr]
        w = s[pool]
        p = w / w.sum() if np.count_nonzero(w) >= n else None
        return idx[pool[rng.choice(pool.size, size=n, replace=False, p=p)]].tolist()

    # ---- bagian dalam
    def _dur_nominal(self, view, i):
        c = CLASS_NAMES[view.device_class[i]]
        n = max(float(view.server.n_known[i]), 0.0)
        return self.b[c] * n * self.epochs + self.o[c] + self.lref[c]

    def _scores(self, t, ids, norm_ids):
        r = sorted(float(self.U[i]) for i in norm_ids if self.U[i] > 0)
        if r:
            clip = r[min(int(len(r) * self.CLIP_Q), len(r) - 1)]
            lo = r[0] * 0.999
            span = max(r[-1] - lo, 1e-4)
        else:
            clip, lo, span = np.inf, 0.0, 1.0
        out = {}
        for i in ids:
            sc = (min(self.U[i], clip) - lo) / span + math.sqrt(0.1 * math.log(t) / self.L[i])
            if self.D[i] > self.T:
                sc *= (self.T / self.D[i]) ** self.ALPHA
            out[i] = abs(sc)
        return out

    def select(self, view):
        n_all = view.device_class.size
        if self.N is None:
            self._init(n_all)
        t, K, rng = view.t, view.k, view.rng

        # pacer (kode)
        self.hist.append(self.last_exploit_util)
        W = self.PACER_STEP
        if t >= 2 * W and t % W == 0:
            self.theta = self.pacer_update(self.theta, sum(self.hist[-2 * W:-W]),
                                           sum(self.hist[-W:]), self.PACER_DELTA)
        dur = np.array([self.D[i] if self.count[i] > 0 else self._dur_nominal(view, i)
                        for i in range(n_all)])
        self.T = (np.inf if self.theta >= 100.0 else
                  float(np.sort(dur)[min(int(n_all * self.theta / 100.0), n_all - 1)]))

        bl = self.blacklist(self.count, self.BL_LIMIT, self.BL_MAX_FRAC)
        elig = [int(i) for i in view.eligible]
        free = [i for i in elig if i not in bl]
        expl = [i for i in free if self.count[i] > 0]
        unexp = [i for i in free if self.count[i] == 0]
        s = self._scores(t, [i for i in elig if self.count[i] > 0], expl)

        n_slots = min(K, len(elig))
        n_exploit = max(0, min(K - int(K * self.eps), len(expl), n_slots))
        picks = (self.cutoff_sample(expl, [s[i] for i in expl], n_exploit, self.CUTOFF, rng)
                 if n_exploit else [])
        self._exploit_picks = list(picks)

        n_explore = min(len(unexp), n_slots - len(picks))
        if n_explore:
            init = {}
            for i in unexp:
                d_nom = self._dur_nominal(view, i)
                r0 = max(float(view.server.n_known[i]), 0.0)
                init[i] = r0 * (self.T / d_nom) ** self.ALPHA if d_nom > self.T else r0
            top = sorted(unexp, key=lambda i: (-init[i], i))[:int(self.SAMPLE_WINDOW * n_explore)]
            w = np.array([init[i] for i in top])
            p = w / w.sum() if np.count_nonzero(w) >= n_explore else None
            picks += [top[j] for j in rng.choice(len(top), size=n_explore, replace=False, p=p)]

        fill = 0
        for group in (expl, [i for i in elig if i in bl]):
            for i in sorted((i for i in group if i not in picks), key=lambda i: (-s[i], i)):
                if len(picks) >= n_slots:
                    break
                picks.append(i)
                fill += 1

        self._log = {"theta": self.theta, "T_s": None if np.isinf(self.T) else self.T,
                     "eps_used": self.eps, "n_blacklist": len(bl), "fill_c5": fill,
                     "n_exploit": len(self._exploit_picks), "n_explore": n_explore}
        self.eps = max(self.EPS_MIN, self.eps * self.EPS_DECAY)
        return picks

    def after_round(self, view, sel, part):
        for p in part:
            i = p["i"]
            self.U[i] = p["num_samples"] * p["ell"]
            self.D[i] = p["train_time_s"] + p["latency_ms"] / 1000.0
            self.L[i] = view.t
            self.count[i] += 1
        ex = [self.U[i] for i in self._exploit_picks]
        self.last_exploit_util = float(np.mean(ex)) if ex else 0.0

    def queues(self):
        return dict(self._log)

def class_latency_ref(traces: dict) -> dict:
    """L_ref,c (detik) = median jejak latensi kalibrasi per kelas."""
    return {
        c: float(
            np.median(
                np.concatenate([
                    np.asarray(v, dtype=float)
                    for v in traces[c].values()
                ])
            )
        ) / 1000.0
        for c in traces
    }


class YangAoU:
    """Yang et al., ICASSP'20 (arXiv 1910.14648), DIADAPTASI menurut SPEC 9.7d."""
    uses_heartbeat = False
    oracle = False
    respects_k = True

    def __init__(self, traces: dict, alpha: float = 1.0):
        self.lref = class_latency_ref(traces)
        self.alpha = float(alpha)
        self.name = "yang_aou" if self.alpha == 1.0 else f"yang_aou_a{self.alpha:g}"
        self.aou = None

    @staticmethod
    def f_alpha(x, alpha):
        x = np.asarray(x, dtype=float)
        return np.log1p(x) if alpha == 1.0 else x ** (1.0 - alpha) / (1.0 - alpha)

    def select(self, view):
        if self.aou is None:
            self.aou = np.zeros(view.device_class.size, dtype=np.int64)
        elig = view.eligible
        lat = np.asarray(view.server.latency_estimates()["ewma"], dtype=float)[elig] / 1000.0
        ref = np.array([self.lref[CLASS_NAMES[view.device_class[i]]] for i in elig])
        lat = np.where(np.isfinite(lat), lat, ref)
        pr = self.f_alpha(self.aou[elig], self.alpha) / lat
        order = np.lexsort((view.rng.random(elig.size), -pr))
        return elig[order[:min(view.k, elig.size)]].tolist()

    def after_round(self, view, sel, part):
        m = np.zeros(self.aou.size, dtype=bool)
        m[np.asarray(sel, dtype=np.int64)] = True
        self.aou = np.where(m, 0, self.aou + 1)

def load_fresco_params(path: str = "param_fresco.json"):
    """ē dan Ā dari keluaran 4.5a (SPEC 9.6b)."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return float(d["e_bar_j"]), float(d["A_bar"])


class FRESCO:
    """FRESCO (SPEC 9.1, 9.1a, 9.8a): Ψ = V·Û + Z·ã − Q·ẽ − γ·l̃; cold-start bersama; Top-K."""
    oracle = False
    respects_k = True

    def __init__(self, traces, e_bar, a_bar, V=1.0, gamma=0.0, variant="V1", z_mode="age",
                 use_q=True, slot=False, q_slots=1, heartbeat=True, energy_est="shrink",
                 latency_est="ewma", name="fresco"):
        if z_mode not in ("age", "freq", "none") or variant not in ("V1", "V2"):
            raise ValueError("z_mode atau variant tidak dikenal")
        self.lref = class_latency_ref(traces)
        self.e_bar, self.a_bar = float(e_bar), float(a_bar)
        self.V, self.gamma, self.variant = float(V), float(gamma), variant
        self.z_mode = "none" if slot else z_mode
        self.use_q, self.slot, self.q_slots = bool(use_q), bool(slot), int(q_slots)
        self.uses_heartbeat = bool(heartbeat)
        self.energy_est, self.latency_est = energy_est, latency_est
        self.name = name
        self.N = None

    def _init(self, n):
        self.N = n
        self.Q = 0.0
        self.Z = np.zeros(n)
        self.a = np.zeros(n, dtype=np.int64)
        self.part = np.zeros(n, dtype=bool)
        self._log = {}

    def _utility(self, view, ids):
        srv = view.server
        if self.uses_heartbeat:
            mask = np.zeros(self.N, dtype=bool)
            mask[ids] = True
            u = np.asarray(srv.utility(mask, self.variant), dtype=float)[ids]
        else:
            ell = np.asarray(srv.ell, dtype=float)[ids]
            u = (_rank01(ell) if self.variant == "V1"
                 else np.asarray(srv.n_at_tau, dtype=float)[ids] * ell)
            u = np.minimum(u, np.percentile(u, 95.0))
        if self.variant == "V2":
            u = u / max(float(np.max(u)), 1e-12)
        return u

    def scores(self, view, ids):
        ids = np.asarray(ids, dtype=np.int64)
        srv = view.server
        u = self._utility(view, ids)
        e_til = view.k * np.asarray(srv.energy_estimates()[self.energy_est], dtype=float)[ids] / self.e_bar
        l_hat = np.asarray(srv.latency_estimates()[self.latency_est], dtype=float)[ids] / 1000.0
        ref = np.array([self.lref[CLASS_NAMES[view.device_class[i]]] for i in ids])
        if self.z_mode == "age":
            zt = self.Z[ids] * self.a[ids]
        elif self.z_mode == "freq":
            zt = self.Z[ids]
        else:
            zt = np.zeros(ids.size)
        q = self.Q if self.use_q else 1.0
        return self.V * u + zt - q * e_til - self.gamma * (l_hat / ref)

    def select(self, view):
        if self.N is None:
            self._init(view.device_class.size)
        elig = view.eligible
        n_slots = min(view.k, elig.size)
        cold = [int(i) for i in elig if not self.part[i]]
        picks = []
        if cold:
            s_arg, rnd = LegacyCS.legacy_args(view.seed, view.t)
            picks = [c - 1 for c in cs._random_sample([i + 1 for i in cold], view.k, s_arg + rnd)]
        rest = [int(i) for i in elig if self.part[i]]
        slot_used = 0
        if self.slot:
            old = sorted((i for i in rest if self.a[i] >= self.a_bar), key=lambda i: (-self.a[i], i))
            for i in old[:self.q_slots]:
                if len(picks) < n_slots:
                    picks.append(i)
                    slot_used += 1
        rest = [i for i in rest if i not in picks]
        m = n_slots - len(picks)
        if m > 0 and rest:
            psi = self.scores(view, rest)
            order = np.lexsort((view.rng.random(len(rest)), -psi))
            picks += [rest[j] for j in order[:m]]
        self._log = {"n_cold": min(len(cold), view.k), "slot_used": slot_used}
        return picks

    def after_round(self, view, sel, part):
        if self.N is None:
            self._init(view.device_class.size)
        self.Q = max(self.Q + sum(p["energy_j"] for p in part) / self.e_bar - 1.0, 0.0)
        elig = np.asarray(view.eligible, dtype=np.int64)
        m = np.zeros(self.N, dtype=bool)
        m[np.asarray(sel, dtype=np.int64)] = True
        lay = np.zeros(self.N, dtype=bool)
        lay[elig] = True
        self.a[lay & self.part & ~m] += 1
        self.a[m] = 1
        self.part |= m
        upd = lay & self.part
        if self.z_mode == "age":
            self.Z[upd] = np.maximum(self.Z[upd] + self.a[upd] - self.a_bar, 0.0)
        elif self.z_mode == "freq" and elig.size:
            rate = min(view.k, elig.size) / elig.size
            self.Z[upd] = np.maximum(self.Z[upd] + rate - m[upd], 0.0)
        self._log.update({"Q": self.Q, "Z": self.Z.tolist(), "a_avail": self.a.tolist()})

    def queues(self):
        return dict(self._log)


def fresco_variants(traces, e_bar, a_bar, **kw):
    """FRESCO utama + 7 ablasi SPEC 9.8a (parameter bersama lewat kw)."""
    b = dict(traces=traces, e_bar=e_bar, a_bar=a_bar, **kw)
    return {
        "fresco": FRESCO(**b),
        "fresco_tanpa_Z": FRESCO(**b, z_mode="none", name="fresco_tanpa_Z"),
        "fresco_Z_frek": FRESCO(**b, z_mode="freq", name="fresco_Z_frek"),
        "fresco_tanpa_Q": FRESCO(**b, use_q=False, name="fresco_tanpa_Q"),
        "fresco_slot": FRESCO(**b, slot=True, name="fresco_slot"),
        "fresco_tanpa_hb": FRESCO(**b, heartbeat=False, energy_est="last", name="fresco_tanpa_hb"),
        "fresco_latensi_last": FRESCO(**b, latency_est="last", name="fresco_latensi_last"),
        "fresco_energi_rasio": FRESCO(**b, energy_est="ratio", name="fresco_energi_rasio"),
    }