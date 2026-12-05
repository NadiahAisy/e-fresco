"""metrik.py - besaran SPEC 5.2 (M1, M2, akurasi akhir, pendukung) dan alat statistik untuk
penyetelan 5.3. Fungsi murni atas larik dan catatan run_federation; tidak menjalankan federasi."""
import math

import numpy as np

N_WORST = 2          # SPEC 9.5: rerata 2 client terburuk dari 21


def smooth3(acc):
    """acc~(t) = rerata acc pada ronde t-2..t (ronde yang ada bila t < 3). Posisi 0 = ronde 1."""
    a = np.asarray(acc, dtype=np.float64)
    c = np.concatenate([[0.0], np.cumsum(a)])
    t = np.arange(1, a.size + 1)
    lo = np.maximum(t - 3, 0)
    return (c[t] - c[lo]) / (t - lo)


def curves(run):
    """(akurasi per ronde, energi teramati kumulatif) dari catatan run_federation."""
    rs = run["rounds"]
    if [int(x["t"]) for x in rs] != list(range(1, len(rs) + 1)):
        raise ValueError("ronde harus berurutan 1..T")
    acc = np.array([float(x["accuracy"]) for x in rs])
    energy = np.cumsum([float(x["round_energy_j"]) for x in rs])
    return acc, energy


def m1(acc_s, energy, tau):
    """Energi sampai acc~ >= tau pertama kali; tersensor bila tidak tercapai."""
    hit = np.flatnonzero(np.asarray(acc_s) >= tau)
    if hit.size == 0:
        return {"reached": False, "t": None, "energy": math.inf}
    k = int(hit[0])
    return {"reached": True, "t": k + 1, "energy": float(energy[k])}


def m2(acc_s, energy, budget, acc0):
    """acc~ pada ronde terakhir dengan energi kumulatif <= B; t = 0 (model awal) bila ronde 1 > B."""
    ok = np.flatnonzero(np.asarray(energy) <= budget)
    if ok.size == 0:
        return {"t": 0, "acc": float(acc0)}
    k = int(ok[-1])
    return {"t": k + 1, "acc": float(acc_s[k])}


def compare_m1(a, b):
    """+1 bila a lebih baik, -1 bila b lebih baik, 0 seri (urutan tersensor SPEC 5.2)."""
    if a["reached"] and (not b["reached"] or a["energy"] < b["energy"]):
        return 1
    if b["reached"] and (not a["reached"] or b["energy"] < a["energy"]):
        return -1
    return 0


def sign_test_p(wins, losses):
    """Uji tanda dua sisi eksak (binomial p = 0,5) atas pasangan tidak seri."""
    n = int(wins) + int(losses)
    if n == 0:
        return 1.0
    k = min(int(wins), int(losses))
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(pvals):
    """p disesuaikan Holm (step-down), urutan asli dipertahankan."""
    p = np.asarray(pvals, dtype=np.float64)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for r, i in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (m - r) * p[i]))
        adj[i] = running
    return adj


def bootstrap_ci_mean(x, rng, n_boot=10000, level=0.90):
    """CI persentil rerata atas seed (sampel ulang seed dengan pengembalian)."""
    x = np.asarray(x, dtype=np.float64)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    a = (1.0 - level) / 2.0
    return float(np.quantile(means, a)), float(np.quantile(means, 1.0 - a))


def noninferior(diff, delta, rng, n_boot=10000):
    """Batas bawah CI 90% dua sisi rerata selisih > -delta (SPEC 5.2)."""
    lo, hi = bootstrap_ci_mean(diff, rng, n_boot, 0.90)
    return bool(lo > -delta), (lo, hi)


def worst_mean(acc_resident, k=N_WORST):
    v = np.asarray(acc_resident, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.sort(v)[:k].mean()) if v.size >= k else float("nan")


def participation(run, n_clients):
    x = np.zeros(int(n_clients))
    for r in run["rounds"]:
        for i in r["selected"]:
            x[int(i)] += 1
    return x


def jain(x):
    x = np.asarray(x, dtype=np.float64)
    q = float(np.sum(x * x))
    return float(np.sum(x) ** 2 / (x.size * q)) if q > 0 else float("nan")


def n_eff(x):
    x = np.asarray(x, dtype=np.float64)
    q = float(np.sum(x * x))
    return float(np.sum(x) ** 2 / q) if q > 0 else float("nan")


def run_metrics(run, acc0, tau, budget, n_clients):
    """Semua besaran per (metode, seed). Metrik akhir diambil pada ronde T."""
    acc, energy = curves(run)
    s = smooth3(acc)
    last = run["rounds"][-1]
    x = participation(run, n_clients)
    return {"m1": m1(s, energy, tau), "m2": m2(s, energy, budget, acc0),
            "acc_final": float(s[-1]), "macro_f1_final": float(last["macro_f1"]),
            "worst_resident": worst_mean(last["acc_resident"]),
            "jain": jain(x), "n_eff": n_eff(x), "energy_total": float(energy[-1])}