"""sensitivitas.py - Tahap 7.3 (SPEC 9.20 a-d): run sensitivitas per faktor; hasil sekunder.
Pemakaian:  py sensitivitas.py <faktor>    |    py sensitivitas.py --daftar
Faktor b_repro wajib lebih dulu dan lolos (hash 30/30 sama dengan konfirmasi.json)."""
import copy
import gzip
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

import konfirmasi as kf
import param_fresco as pf

KONF, KONF_SHA16 = "konfirmasi.json", "c5a73e3fb65c929e"
OUT_FMT, RAW_ROOT = "sens_{}.json", "sensitivitas_raw_rilis"
ALL = "ALL"
DEFAULT_K, DEFAULT_SIGMA = 5, 0.05
FACTORS = {
    "b_repro":        {"methods": ["fresco", "random_selection", "rpow_d10"]},
    "c1_A2.0":        {"methods": ["fresco"], "a_scale": 2.0 / 1.5},
    "c1_A1.2":        {"methods": ["fresco"], "a_scale": 1.2 / 1.5},
    "c2_E0.6":        {"methods": ["fresco"], "e_scale": 0.6 / 0.8},
    "c2_E1.0":        {"methods": ["fresco"], "e_scale": 1.0 / 0.8},
    "c3_yang_a0":     {"methods": ["yang_aou_a0"]},
    "c4_rpow_rerata": {"methods": ["rpow_d10_rerata"]},
    "c5_slot_q2":     {"methods": ["fresco_slot_q2"]},
    "d1_sigma0.10":   {"methods": ALL, "sigma_phi": 0.10},
    "d3_wearable0.7": {"methods": ALL, "sched": {"wearable_avail_night": 0.7}},
    "d2_K3":          {"methods": ALL, "k": 3},
    "d2_K8":          {"methods": ALL, "k": 8},
    "f1_N10_K2": {"methods": ALL, "k": 2, "sched": {"n_clients": 10, "class_counts": {"wearable": 5, "room_hub": 3, "caregiver_pc": 2}}},
    "f1_N15_K4": {"methods": ALL, "k": 4, "sched": {"n_clients": 15, "class_counts": {"wearable": 8, "room_hub": 4, "caregiver_pc": 3}}},
    "f2_N10_K5": {"methods": ALL, "k": 5, "sched": {"n_clients": 10, "class_counts": {"wearable": 5, "room_hub": 3, "caregiver_pc": 2}}},
    "f2_N15_K5": {"methods": ALL, "k": 5, "sched": {"n_clients": 15, "class_counts": {"wearable": 8, "room_hub": 4, "caregiver_pc": 3}}},
}
ORDER = list(FACTORS)

import contextlib  # noqa: E402  (Tahap 8b)
from schedule import CLASS_NAMES  # noqa: E402

REPRO = ("b_repro", "b_repro_8b")


@contextlib.contextmanager
def biaya_nyata(name):
    """SPEC 9.24(b): pengali hanya pada biaya yang dialami (sesudah phi, eps); server tetap
    memakai nominal calibration.json. Pengali diambil dari hasil ukur perangkat nyata;
    aktif hanya untuk faktor yang memiliki kunci cost_scale."""
    sk = FACTORS[name].get("cost_scale")
    cm0 = kf.fl.CostModel
    if not sk:
        yield
        return

    class BiayaNyata(cm0):
        def __init__(self, sc, *a, **kw):
            super().__init__(sc, *a, **kw)
            names = [CLASS_NAMES[c] for c in sc.device_class]

            def col(key):
                return np.array([sk[n][key] for n in names], dtype=np.float64)[None, :]
            self.energy_expected = self.energy_expected * col("energi")
            self.energy = self.energy * col("energi")
            self.train_time = self.train_time * col("waktu")
            self.latency_ms = self.latency_ms * col("latensi")
            for arr in (self.energy_expected, self.energy, self.train_time, self.latency_ms):
                arr.setflags(write=False)

    kf.fl.CostModel = BiayaNyata
    try:
        yield
    finally:
        kf.fl.CostModel = cm0


def sha16_lf(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()[:16]


def out_path(name):
    return OUT_FMT.format(name)


def factor_params(name, cfg):
    f = FACTORS[name]
    return {"e_bar": float(cfg["e_bar"]) * f.get("e_scale", 1.0),
            "a_bar": float(cfg["a_bar"]) * f.get("a_scale", 1.0),
            "k": int(f.get("k", DEFAULT_K)), "sigma_phi": float(f.get("sigma_phi", DEFAULT_SIGMA)),
            "sched": dict(f.get("sched", {}))}


def ctx_from(base, prm, T):
    c = copy.deepcopy(base)
    c["budget"] = T * prm["e_bar"]
    return c


def preflight(name):
    if name not in FACTORS:
        raise SystemExit(f"BERHENTI: faktor tidak dikenal: {name}")
    if os.path.exists(out_path(name)):
        raise SystemExit(f"BERHENTI: {out_path(name)} sudah ada; tiap faktor hanya SEKALI.")
    rd = os.path.join(RAW_ROOT, name)
    if os.path.isdir(rd) and os.listdir(rd):
        raise SystemExit(f"BERHENTI: {rd} tidak kosong.")
    if name != "b_repro":
        p = out_path("b_repro")
        if not os.path.exists(p):
            raise SystemExit("BERHENTI: b_repro belum dijalankan (SPEC 9.20b).")
        with open(p, encoding="utf-8") as f:
            if not json.load(f)["extra"]["repro"]["ok"]:
                raise SystemExit("BERHENTI: b_repro GAGAL; seluruh 7.3 berhenti (SPEC 9.20b).")


def derive_params(k, y, subj, cal, traces, sched=None):
    """Aturan param_fresco.main untuk K lain (E_FACTOR, A_FACTOR, seed dev, sigma 0,05 tetap).
    sched: konfigurasi jadwal faktor (mis. variasi N); None = bawaan (N = 21)."""
    old = pf.K
    pf.K = int(k)
    try:
        rows = []
        for seed in pf.SEEDS:
            sc = pf.build_schedule(y, subj, traces, seed, dict(sched or {}))
            cm = pf.CostModel(sc, cal, traces, pf.fl.LOCAL_EPOCHS, sigma_phi=0.05)
            e_rand, _ = pf.random_rounds(sc, cm, seed)
            a_mean, e_rot = pf.max_age_first(sc, cm, seed)
            rows.append({"e": float(np.median(e_rand)), "a": a_mean,
                         "emin": pf.e_min(sc, cm), "erot": e_rot})
    finally:
        pf.K = old
    med = lambda key: float(np.median([r[key] for r in rows]))
    return {"K": int(k), "e_bar": pf.E_FACTOR * med("e"), "a_bar": pf.A_FACTOR * med("a"),
            "E_min_j": med("emin"), "E_rot_j": med("erot")}


def make_factories(cal, traces, cfg, prm):
    c = dict(cfg)
    c["e_bar"], c["a_bar"] = prm["e_bar"], prm["a_bar"]
    f = kf.factories(cal, traces, c)
    eb, ab, kw = prm["e_bar"], prm["a_bar"], {"V": cfg["V"], "gamma": cfg["gamma"]}
    f["yang_aou_a0"] = lambda: kf.bl.YangAoU(traces, alpha=0.0)
    f["rpow_d10_rerata"] = lambda: kf.bl.PowerOfChoiceRpowD(loss_avg="mean")
    f["fresco_slot_q2"] = lambda: kf.bl.FRESCO(traces, eb, ab, slot=True, q_slots=2,
                                               name="fresco_slot_q2", **kw)
    return f


def fresh_ctx(seed, sc, cfg, prm, X_tr, y, subj, X_te, y_te):
    ref = kf.ac.central_reference(X_tr, y, sc, seed)
    ev = kf.ac.evaluate_params(ref["params"], X_te, y_te, X_tr, y, sc, subj)
    ev_arg = kf.ac.evaluate_params(ref["params_argmax"], X_te, y_te, X_tr, y, sc, subj)
    acc0 = kf.ac.evaluate_params(kf.SoftmaxLinear(seed=seed).get_parameters(), X_te, y_te,
                                 X_tr, y, sc, subj)["accuracy"]
    T = int(sc.T)
    return {"seed": seed, "T": T, "N": len(sc.release_rows), "acc_acuan": ev["accuracy"],
            "acc_acuan_argmax": ev_arg["accuracy"], "acuan_eval": ev,
            "e_star": ref["e_star"], "e_argmax": ref["e_argmax"], "acuan_hash": ref["hash"],
            "acc0": float(acc0), "tau": cfg["rho"] * ev["accuracy"], "budget": T * prm["e_bar"]}


def record(r, ctx, nf, blob):
    rs = r["rounds"]
    sel_ms = [x["select_ms"] for x in rs]
    return {"seed": ctx["seed"], "n_floor": nf,
            "metrics": kf.mt.run_metrics(r, ctx["acc0"], ctx["tau"], ctx["budget"], ctx["N"]),
            "acc": [float(x["accuracy"]) for x in rs],
            "round_energy": [float(x["round_energy_j"]) for x in rs],
            "select_ms_median": float(np.median(sel_ms)), "select_ms_max": float(max(sel_ms)),
            "hb_msgs": int(rs[-1]["hb_msgs"]), "hb_bytes": int(rs[-1]["hb_bytes"]),
            "queues": kf.q_stats(r), "hash": r["hash"],
            "raw_sha16": hashlib.sha256(blob).hexdigest()[:16]}


def main(name):
    preflight(name)
    if "cost_scale" in FACTORS[name]:
        p8 = out_path("b_repro_8b")
        if not os.path.exists(p8):
            raise SystemExit("BERHENTI: b_repro_8b belum dijalankan (SPEC 9.24d).")
        with open(p8, encoding="utf-8") as f8:
            if not json.load(f8)["extra"]["repro"]["ok"]:
                raise SystemExit("BERHENTI: b_repro_8b GAGAL (SPEC 9.24d).")
    if kf.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    head = kf.git("rev-parse", "HEAD")
    rawk = open(KONF, "rb").read()
    if sha16_lf(rawk) != KONF_SHA16:
        raise SystemExit("BERHENTI: hash konfirmasi.json berubah")
    K = json.loads(rawk)
    cfg = kf.load_config()
    eb0, ab0 = kf.bl.load_fresco_params()
    if (float(eb0), float(ab0)) != (cfg["e_bar"], cfg["a_bar"]):
        raise SystemExit("BERHENTI: e_bar/a_bar di config != param_fresco")
    t_all = time.perf_counter()

    y, subj, cal = kf.load_inputs(kf.DATA, kf.CALIB)
    X_tr, X_te, y_te = kf.fl.load_arrays(kf.DATA, y, subj)
    y = np.asarray(y, dtype=np.int64)
    traces = kf.load_latency_traces(cal, kf.merged_config())

    prm, extra = factor_params(name, cfg), {}
    if "cost_scale" in FACTORS[name]:
        extra.update(spec_8b="9.24", cost_scale=FACTORS[name]["cost_scale"])
    if "k" in FACTORS[name]:
        d5 = derive_params(DEFAULT_K, y, subj, cal, traces)
        if abs(d5["e_bar"] - cfg["e_bar"]) > 1e-12 * cfg["e_bar"] or \
                abs(d5["a_bar"] - cfg["a_bar"]) > 1e-12 * cfg["a_bar"]:
            raise SystemExit(f"BERHENTI: turunan K=5 {d5} != config terkunci")
        dk = derive_params(prm["k"], y, subj, cal, traces, sched=prm["sched"])
        prm["e_bar"], prm["a_bar"] = dk["e_bar"], dk["a_bar"]
        extra["derivation"] = {"K5_check": d5, "K": dk, "feasible_E_min_lt_e_bar": dk["E_min_j"] < dk["e_bar"]}
    if "e_scale" in FACTORS[name]:
        with open("param_fresco.json", encoding="utf-8") as f:
            emin = float(json.load(f)["E_min_j"])
        extra["feasibility"] = {"E_min_j": emin, "e_bar": prm["e_bar"], "feasible_E_min_lt_e_bar": emin < prm["e_bar"]}

    fac = make_factories(cal, traces, cfg, prm)
    methods = list(K["methods"]) if FACTORS[name]["methods"] == ALL else list(FACTORS[name]["methods"])
    raw_dir = os.path.join(RAW_ROOT, name)
    os.makedirs(raw_dir, exist_ok=True)
    print(f"faktor {name}: {json.dumps(prm)}  metode {len(methods)}")

    ctxs, runs = [], {m: [] for m in methods}
    for i, seed in enumerate(kf.SEEDS):
        t0 = time.perf_counter()
        base = K["seeds_ctx"][i]
        if base["seed"] != seed:
            raise SystemExit("BERHENTI: urutan seed konfirmasi tidak sejajar")
        sc = kf.build_schedule(y, subj, traces, seed, prm["sched"])
        if int(sc.T) != int(base["T"]):
            raise SystemExit("BERHENTI: T jadwal != konfirmasi")
        ctx = (fresh_ctx(seed, sc, cfg, prm, X_tr, y, subj, X_te, y_te) if prm["sched"]
               else ctx_from(base, prm, int(sc.T)))
        ctxs.append(ctx)
        for m in methods:
            sel = fac[m]()
            if sel.name != m:
                raise SystemExit(f"BERHENTI: nama selektor {sel.name} != {m}")
            nf = int(cfg["n_min"]) if kf.is_fresco(m) else 1
            with biaya_nyata(name):
                r = kf.fl.run_federation(sel, sc, cal, traces, X_tr, y, subj, X_te, y_te, seed=seed,
                                         n_floor=nf, k=prm["k"], sigma_phi=prm["sigma_phi"])
            blob = gzip.compress(json.dumps(r, default=kf._np).encode("utf-8"), mtime=0)
            with open(os.path.join(raw_dir, f"{m}__{seed}.json.gz"), "wb") as f:
                f.write(blob)
            runs[m].append(record(r, ctx, nf, blob))
        print(f"seed {seed}  {time.perf_counter() - t0:6.1f} s  (total {time.perf_counter() - t_all:7.1f} s)")

    if name in REPRO:
        same = {m: [a["hash"] == b["hash"] for a, b in zip(runs[m], K["runs"][m])] for m in methods}
        ok = all(len(v) == len(kf.SEEDS) and all(v) for v in same.values())
        extra["repro"] = {"ok": bool(ok), "same_per_method": {m: int(sum(v)) for m, v in same.items()}}
        print("REPRO:", "LOLOS" if ok else "GAGAL", extra["repro"]["same_per_method"])

    res = {"factor": name, "spec": "9.20", "git_head": head, "python": platform.python_version(),
           "numpy": np.__version__, "config_sha16": kf.CONFIG_SHA16, "konfirmasi_sha16": KONF_SHA16,
           "params": prm, "methods": methods, "seeds": kf.SEEDS, "seeds_ctx": ctxs, "runs": runs,
           "extra": extra, "runtime_s": round(time.perf_counter() - t_all, 1)}
    text = json.dumps(res, ensure_ascii=False, indent=1, default=kf._np)
    with open(out_path(name), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"selesai {res['runtime_s']} s; sha256 {out_path(name)} "
          f"{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")
    if name in REPRO and not extra["repro"]["ok"]:
        raise SystemExit("BERHENTI: reproduksi gagal; jangan jalankan faktor lain.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("pemakaian: py sensitivitas.py <faktor> | --daftar")
    if sys.argv[1] == "--daftar":
        for n in ORDER:
            print(n, FACTORS[n])
    else:
        main(sys.argv[1])