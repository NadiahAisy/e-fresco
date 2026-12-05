"""
client_selection.py (v2, Tahap 0)
Versi ramping dari client_selection S6. Perilaku tiap metode identik
dengan S6 (diverifikasi oleh test_equivalence.py).

Metode:
    no_selection      : semua client online (tanpa batas K)
    random_selection  : acak hingga K dari client online
    energy_only_cs    : prioritas cold-start, lalu ranking energi
    latency_only_cs   : prioritas cold-start, lalu ranking latensi
    fixed_weight_cs   : prioritas cold-start, lalu skor 0.5E + 0.5L
    adaptive_weight   : prioritas cold-start, lalu skor alpha*E + beta*L,
                        alpha = clip(a0 + lambda*(mean E_norm - mean L_norm))
Aturan umum:
    1. Client offline tidak pernah dipilih.
    2. Ronde 1 = warm-up: semua client online dipilih.
    3. Skor lebih rendah = prioritas lebih tinggi (E dan L adalah biaya).
    4. Bobot adaptif dihitung dari SEMUA profil yang diketahui (termasuk
       latest-known profile client offline); ranking hanya pada client
       online yang berprofil.
"""
import numpy as np
from config import RANDOM_SEED

ALPHA_BASE = 0.5
LAMBDA_ADAPT = 0.3
ALPHA_MIN = 0.2
ALPHA_MAX = 0.8
FIXED_ALPHA = 0.5
FIXED_BETA = 0.5

ENERGY_KEY = "estimated_energy_joules"
LATENCY_KEY = "communication_latency_ms"

VALID_METHODS = {
    "no_selection", "random_selection",
    "energy_only_cs", "latency_only_cs", "fixed_weight_cs",
    "adaptive_weight",
}
COST_METHODS = {"energy_only_cs", "latency_only_cs",
                "fixed_weight_cs", "adaptive_weight"}


def _has_profile(profile):
    if profile is None:
        return False
    if not isinstance(profile, dict):
        raise ValueError("Profil harus berupa dictionary.")
    if ENERGY_KEY not in profile or LATENCY_KEY not in profile:
        return False
    e, l = float(profile[ENERGY_KEY]), float(profile[LATENCY_KEY])
    if not (np.isfinite(e) and np.isfinite(l)) or e < 0 or l < 0:
        raise ValueError("Nilai energi/latensi profil tidak valid.")
    return True


def min_max_normalize(values):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return v
    lo, hi = float(v.min()), float(v.max())
    if np.isclose(hi, lo):
        return np.zeros_like(v)
    return (v - lo) / (hi - lo)


def _norm_metric(ids, profiles, key):
    return min_max_normalize([float(profiles[c][key]) for c in ids])


def _random_sample(ids, k, seed):
    ids = list(ids)
    if k <= 0 or not ids:
        return []
    k = min(k, len(ids))
    idx = np.random.default_rng(seed).choice(len(ids), size=k, replace=False)
    return [ids[int(i)] for i in idx]


def adaptive_weights(profiles, profiled_ids):
    """alpha = clip(a0 + lambda*(mean E_norm - mean L_norm)), beta = 1 - alpha."""
    if not profiled_ids:
        return {"energy": ALPHA_BASE, "latency": 1.0 - ALPHA_BASE,
                "mean_normalized_energy": None,
                "mean_normalized_latency": None,
                "num_profiled_clients": 0, "status": "no_profile"}
    me = float(np.mean(_norm_metric(profiled_ids, profiles, ENERGY_KEY)))
    ml = float(np.mean(_norm_metric(profiled_ids, profiles, LATENCY_KEY)))
    a = float(np.clip(ALPHA_BASE + LAMBDA_ADAPT * (me - ml),
                      ALPHA_MIN, ALPHA_MAX))
    return {"energy": a, "latency": 1.0 - a,
            "mean_normalized_energy": me, "mean_normalized_latency": ml,
            "num_profiled_clients": len(profiled_ids), "status": "calculated"}


def method_weights(method, profiles, profiled_ids):
    if method == "energy_only_cs":
        return {"energy": 1.0, "latency": 0.0}
    if method == "latency_only_cs":
        return {"energy": 0.0, "latency": 1.0}
    if method == "fixed_weight_cs":
        return {"energy": FIXED_ALPHA, "latency": FIXED_BETA}
    if method == "adaptive_weight":
        return adaptive_weights(profiles, profiled_ids)
    return {"energy": None, "latency": None}


def weighted_scores(ids, profiles, alpha, beta):
    if not ids:
        return {}
    s = (alpha * _norm_metric(ids, profiles, ENERGY_KEY)
         + beta * _norm_metric(ids, profiles, LATENCY_KEY))
    return {c: float(v) for c, v in zip(ids, s)}


def select_clients(client_ids, profiles, top_k, method="adaptive_weight",
                   seed=RANDOM_SEED, round_number=1, availability=None,
                   **_unused):
    """Antarmuka sama dengan S6; argumen tambahan (ages, entropy) diabaikan."""
    client_ids = list(client_ids)
    profiles = profiles or {}
    if not client_ids or len(set(client_ids)) != len(client_ids):
        raise ValueError("client_ids kosong atau tidak unik.")
    if method not in VALID_METHODS:
        raise ValueError(f"Metode tidak dikenal: {method}")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k harus integer >= 1.")
    if not isinstance(round_number, int) or round_number < 1:
        raise ValueError("round_number harus integer >= 1.")

    # 1) Availability filtering
    if availability is None:
        available = list(client_ids)
    elif isinstance(availability, dict):
        available = [c for c in client_ids if bool(availability.get(c, False))]
    else:
        aset = set(availability)
        available = [c for c in client_ids if c in aset]

    profiled_all = [c for c in client_ids if _has_profile(profiles.get(c))]
    pset = set(profiled_all)
    avail_profiled = [c for c in available if c in pset]
    cold = [c for c in available if c not in pset]

    weights = method_weights(method, profiles, profiled_all)
    result = {"available_clients": available, "profiled_clients": avail_profiled,
              "cold_start_clients": cold, "cold_start_selected": [],
              "ranking": [], "scores": {}, "weights": weights,
              "warmup": False, "round_number": round_number, "method": method}

    if not available:
        return {**result, "selected_clients": [], "available_clients": [],
                "profiled_clients": [], "cold_start_clients": [],
                "profile_status": "no_available_clients"}

    # 2) Warm-up dan no_selection
    if round_number == 1 or method == "no_selection":
        return {**result, "selected_clients": available, "ranking": available,
                "warmup": round_number == 1,
                "profile_status": ("warmup_all_available" if round_number == 1
                                   else "all_available_selected")}

    # 3) Random
    if method == "random_selection":
        sel = _random_sample(available, top_k, seed + round_number)
        return {**result, "selected_clients": sel, "ranking": sel,
                "profile_status": "random_selection"}

    # 4) Metode berbasis biaya dengan prioritas cold-start
    cold_sel = _random_sample(cold, top_k, seed + round_number)
    remaining = max(0, top_k - len(cold_sel))
    ranking, scores, scored_sel = [], {}, []
    if remaining > 0 and avail_profiled:
        scores = weighted_scores(avail_profiled, profiles,
                                 weights["energy"], weights["latency"])
        ranking = sorted(avail_profiled, key=lambda c: scores[c])  # sort stabil
        scored_sel = ranking[:remaining]
    selected = list(dict.fromkeys(cold_sel + scored_sel))
    if not selected:  # pengaman; secara logika tidak tercapai
        selected = _random_sample(available, top_k, seed + round_number)
    return {**result, "selected_clients": selected, "ranking": ranking,
            "scores": scores, "cold_start_selected": cold_sel,
            "profile_status": "cost_ranked"}