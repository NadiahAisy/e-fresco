"""analisis.py - Tahap 6.6: uji SPEC 5.2 / 9.17 pada konfirmasi.json."""
import hashlib
import json
import platform

import numpy as np
import scipy
from scipy.stats import wilcoxon

import metrik as mt
from konfirmasi import UTAMA

IN, OUT = "konfirmasi.json", "analisis_konfirmasi.json"
ALPHA, BOOT_KEY = 0.05, 5201
SETTINGS = {"utama": (0.95, True, 1.0, 0.01, "acc_acuan"),
            "rho_0.90": (0.90, True, 1.0, 0.01, "acc_acuan"),
            "tanpa_perataan": (0.95, False, 1.0, 0.01, "acc_acuan"),
            "B_setengah": (0.95, True, 0.5, 0.01, "acc_acuan"),
            "delta_2pp": (0.95, True, 1.0, 0.02, "acc_acuan"),
            "acuan_argmaks": (0.95, True, 1.0, 0.01, "acc_acuan_argmax")}


def wilcoxon_p(d):
    d = np.asarray(d, dtype=np.float64)
    if d.size == 0 or np.all(d == 0):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def metrics_variant(rec, ctx, rho, smooth, bscale, akey="acc_acuan"):
    acc = np.asarray(rec["acc"], dtype=np.float64)
    energy = np.cumsum(rec["round_energy"])
    s = mt.smooth3(acc) if smooth else acc
    return {"m1": mt.m1(s, energy, rho * ctx[akey]),
            "m2": mt.m2(s, energy, bscale * ctx["budget"], ctx["acc0"]),
            "acc_final": float(s[-1]),
            "macro_f1_final": rec["metrics"]["macro_f1_final"],
            "worst_resident": rec["metrics"]["worst_resident"]}


def method_metrics(data, name, rho, smooth, bscale, akey="acc_acuan"):
    out = []
    for rec, ctx in zip(data["runs"][name], data["seeds_ctx"]):
        if rec["seed"] != ctx["seed"]:
            raise SystemExit("BERHENTI: urutan seed tidak sejajar")
        out.append(metrics_variant(rec, ctx, rho, smooth, bscale, akey))
    return out


def check_consistency(data):
    rho = data["config"]["rho"]
    for name, recs in data["runs"].items():
        for rec, ctx in zip(recs, data["seeds_ctx"]):
            v, m = metrics_variant(rec, ctx, rho, True, 1.0), rec["metrics"]
            if v["m1"] != m["m1"] or v["m2"] != m["m2"] or v["acc_final"] != m["acc_final"]:
                raise SystemExit(f"BERHENTI: metrik {name} seed {rec['seed']} tidak konsisten")


def _dir(d):
    d = np.asarray(d, dtype=np.float64)
    if d.size == 0:
        return 0
    m = float(np.median(d))
    return int(np.sign(m if m != 0 else float(np.mean(d))))


def _paired(fs, xs, key):
    d = np.array([f[key] - x[key] for f, x in zip(fs, xs)], dtype=np.float64)
    return d[np.isfinite(d)]


def compare(fm, xm, delta, key):
    cmp = [mt.compare_m1(f["m1"], x["m1"]) for f, x in zip(fm, xm)]
    w, l = cmp.count(1), cmp.count(-1)
    d_m2 = np.array([f["m2"]["acc"] - x["m2"]["acc"] for f, x in zip(fm, xm)])
    d_acc = _paired(fm, xm, "acc_final")
    ok, ci = mt.noninferior(d_acc, delta, np.random.default_rng([BOOT_KEY, int(key)]))
    out = {"m1": {"wins": w, "losses": l, "p": mt.sign_test_p(w, l), "dir": int(np.sign(w - l))},
           "m2": {"median": float(np.median(d_m2)), "p": wilcoxon_p(d_m2), "dir": _dir(d_m2)},
           "acc": {"noninferior": ok, "ci90": [ci[0], ci[1]], "mean": float(np.mean(d_acc)),
                   "p_better": float(np.mean(d_acc > 0))}}
    for k, name in (("macro_f1_final", "macro_f1"), ("worst_resident", "worst")):
        d = _paired(fm, xm, k)
        out[name] = {"median": float(np.median(d)) if d.size else float("nan"),
                     "p": wilcoxon_p(d), "dir": _dir(d)}
    return out


def judge(comps, alpha=ALPHA):
    xs = list(comps)
    p1 = mt.holm([comps[x][k]["p"] for x in xs for k in ("m1", "m2")])
    p2 = mt.holm([comps[x][k]["p"] for x in xs for k in ("macro_f1", "worst")])
    out = {}
    for j, x in enumerate(xs):
        c = comps[x]
        adj = {"m1": float(p1[2 * j]), "m2": float(p1[2 * j + 1]),
               "macro_f1": float(p2[2 * j]), "worst": float(p2[2 * j + 1])}
        better = {k: bool(adj[k] < alpha and c[k]["dir"] > 0) for k in adj}
        worse = {k: bool(adj[k] < alpha and c[k]["dir"] < 0) for k in adj}
        a, b, n_worse = bool(c["acc"]["noninferior"]), better["m1"] or better["m2"], sum(worse.values())
        out[x] = {"p_holm": adj, "better": better, "worse": worse, "a": a, "b": b,
                  "c": n_worse <= 1, "n_worse": n_worse, "unggul": bool(a and b and n_worse <= 1)}
    return out, all(v["unggul"] for v in out.values())


def evaluate(data, rho, smooth, bscale, delta, akey, against):
    fm = method_metrics(data, "fresco", rho, smooth, bscale, akey)
    comps = {x: compare(fm, method_metrics(data, x, rho, smooth, bscale, akey), delta, k)
             for k, x in enumerate(against)}
    jud, dom = judge(comps)
    return comps, jud, dom


def pareto(points):
    out = []
    for a, (ea, aa) in points.items():
        dominated = any(eb <= ea and ab >= aa and (eb < ea or ab > aa)
                        for b, (eb, ab) in points.items() if b != a)
        if not dominated:
            out.append(a)
    return sorted(out)


def _ci(v):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    lo, hi = mt.bootstrap_ci_mean(v, np.random.default_rng([BOOT_KEY, 999]), 10000, 0.95)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "ci95": [lo, hi]}


def describe(ms, recs):
    e_r = [m["m1"]["energy"] for m in ms if m["m1"]["reached"]]
    met = lambda k: [r["metrics"][k] for r in recs]
    out = {"acc_final": _ci([m["acc_final"] for m in ms]), "m2": _ci([m["m2"]["acc"] for m in ms]),
           "m1_reached_frac": float(np.mean([m["m1"]["reached"] for m in ms])),
           "m1_energy_median_reached": float(np.median(e_r)) if e_r else None,
           "energy_total": _ci(met("energy_total")), "macro_f1": _ci(met("macro_f1_final")),
           "worst_resident": _ci(met("worst_resident")), "jain": _ci(met("jain")),
           "n_eff": _ci(met("n_eff")),
           "select_ms_median": float(np.median([r["select_ms_median"] for r in recs])),
           "select_ms_max": float(np.max([r["select_ms_max"] for r in recs])),
           "hb_msgs_median": float(np.median([r["hb_msgs"] for r in recs])),
           "hb_bytes_median": float(np.median([r["hb_bytes"] for r in recs]))}
    qs = [r["queues"] for r in recs if r["queues"]]
    if qs:
        out["queues"] = {k: float(np.median([q[k] for q in qs])) for k in qs[0]}
    return out


def main():
    raw = open(IN, "rb").read()
    data = json.loads(raw)
    check_consistency(data)
    ablations = [m for m in data["methods"] if m.startswith("fresco_")]
    res = {"input_sha16": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()[:16],
           "scipy": scipy.__version__, "python": platform.python_version(), "settings": {}}
    for name, (rho, smooth, bscale, delta, akey) in SETTINGS.items():
        comps, jud, dom = evaluate(data, rho, smooth, bscale, delta, akey, UTAMA)
        res["settings"][name] = {"params": [rho, smooth, bscale, delta, akey],
                                 "comparisons": comps, "judgement": jud, "dominan": dom}
    comps, jud, _ = evaluate(data, *SETTINGS["utama"], ablations)
    res["ablations"] = {"comparisons": comps, "judgement": jud}
    desc, points = {}, {}
    for m in data["methods"]:
        ms = method_metrics(data, m, 0.95, True, 1.0)
        desc[m] = describe(ms, data["runs"][m])
        points[m] = (float(np.median([r["metrics"]["energy_total"] for r in data["runs"][m]])),
                     float(np.median([x["acc_final"] for x in ms])))
    res.update({"descriptive": desc, "pareto_points": points, "pareto": pareto(points),
                "fresco_eq_latensi_last": int(sum(data["fresco_eq_latensi_last"]))})

    U = res["settings"]["utama"]
    print("UTAMA (konfirmasi 2000-2029): FRESCO vs pembanding")
    print(f"{'pembanding':20s} (a) (b) kalah UNGGUL  dAcc rerata [CI90] pp      M1 m/k  pHolm   M2 med pp  pHolm")
    for x in UTAMA:
        c, j = U["comparisons"][x], U["judgement"][x]
        print(f"{x:20s}  {'Y' if j['a'] else 'T'}   {'Y' if j['b'] else 'T'}  {j['n_worse']:3d}   "
              f"{'YA' if j['unggul'] else 'tidak':5s}  {c['acc']['mean'] * 100:+6.2f} "
              f"[{c['acc']['ci90'][0] * 100:+6.2f};{c['acc']['ci90'][1] * 100:+6.2f}]  "
              f"{c['m1']['wins']:2d}/{c['m1']['losses']:2d} {j['p_holm']['m1']:6.3f}  "
              f"{c['m2']['median'] * 100:+6.2f}    {j['p_holm']['m2']:6.3f}")
    print("DOMINAN:", U["dominan"])
    for name, s in res["settings"].items():
        n = sum(v["unggul"] for v in s["judgement"].values())
        print(f"  sensitivitas {name:15s}: unggul atas {n}/{len(UTAMA)}, dominan {s['dominan']}")
    print("Pareto:", res["pareto"])
    print(f"fresco == fresco_latensi_last: {res['fresco_eq_latensi_last']}/{len(data['seeds'])} seed")
    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("sha256", OUT, hashlib.sha256(text.encode("utf-8")).hexdigest()[:16])


if __name__ == "__main__":
    main()