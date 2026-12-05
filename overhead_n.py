"""overhead_n.py - Tahap 7.3 faktor e (SPEC 9.20e): waktu select() terhadap N.
Benchmark, bukan simulasi FL. Jalankan saat laptop tidak dipakai.  Pemakaian: py overhead_n.py"""
import hashlib
import json
import os
import platform
import time

import numpy as np

import fl_loop as fl
import konfirmasi as kf

OUT = "overhead_n.json"
NS = [10, 100, 1000, 10000]
METHODS = ["random_selection", "rpow_d10", "oort", "yang_aou", "fresco"]
K, WARM, REPS, SEED = 5, 3, 30, 7000
SHARE = {"wearable": 11, "room_hub": 5, "caregiver_pc": 5}


def device_classes(n, seed=SEED):
    names = list(fl.CLASS_NAMES)
    tot = sum(SHARE.values())
    cnt = [int(round(n * SHARE[c] / tot)) for c in names]
    cnt[0] += n - sum(cnt)
    arr = np.repeat(np.arange(len(names)), cnt)
    return np.random.default_rng(seed).permutation(arr).astype(np.int64)


def setup():
    _, _, cal = kf.load_inputs(kf.DATA, kf.CALIB)
    traces = kf.load_latency_traces(cal, kf.merged_config())
    return cal, traces, kf.load_config()


def make_server(cal, dc):
    p = fl.class_params(cal)
    names = [fl.CLASS_NAMES[c] for c in dc]
    return fl.ServerState(e_nominal=[p[c]["e"] for c in names],
                          cv=[p[c]["cv"] for c in names], epochs=fl.LOCAL_EPOCHS)


def time_method(make, cal, n, warm, reps):
    dc = device_classes(n)
    server = make_server(cal, dc)
    sel = make()
    rng_n = np.random.default_rng([SEED, n])
    report = np.ones(n, dtype=bool)
    elig = np.arange(n, dtype=np.int64)
    elig.setflags(write=False)
    out = []
    for t in range(1, warm + reps + 1):
        if sel.uses_heartbeat:
            server.heartbeat(t, report, rng_n.integers(1, 50, size=n))
        view = fl.ServerView(t=t, seed=SEED, eligible=elig, k=K,
                             rng=np.random.default_rng([SEED, t, fl.SELECT_STREAM]),
                             server=server, device_class=dc, cost=None)
        t0 = time.perf_counter()
        chosen = sel.select(view)
        ms = (time.perf_counter() - t0) * 1000.0
        if len(chosen) == 0 or len(set(chosen)) != len(chosen):
            raise RuntimeError("seleksi tidak sah")
        if t > warm:
            out.append(ms)
    return out


def bench(methods, ns, warm=WARM, reps=REPS, env=None):
    cal, traces, cfg = env or setup()
    fac = kf.factories(cal, traces, cfg)
    res = {}
    for m in methods:
        res[m] = {}
        for n in ns:
            try:
                x = np.array(time_method(fac[m], cal, n, warm, reps))
                res[m][str(n)] = {"status": "ok", "median_ms": float(np.median(x)),
                                  "p95_ms": float(np.percentile(x, 95)), "n_calls": int(x.size)}
            except Exception as e:
                res[m][str(n)] = {"status": "tidak terukur", "alasan": f"{type(e).__name__}: {e}"[:300]}
    return res


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada; faktor e hanya SEKALI.")
    if kf.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    head = kf.git("rev-parse", "HEAD")
    t_all = time.perf_counter()
    res = bench(METHODS, NS)
    out = {"spec": "9.20e", "git_head": head, "python": platform.python_version(),
           "numpy": np.__version__, "machine": {"platform": platform.platform(),
           "processor": platform.processor(), "cpu_count": os.cpu_count()},
           "K": K, "warmup": WARM, "reps": REPS, "seed": SEED, "class_share": SHARE,
           "catatan": "keadaan server: heartbeat sintetis, tanpa riwayat partisipasi; hanya select() diukur",
           "results": res, "runtime_s": round(time.perf_counter() - t_all, 1)}
    text = json.dumps(out, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("metode".ljust(20) + "".join(f"N={n}".rjust(18) for n in NS))
    for m in METHODS:
        cells = []
        for n in NS:
            r = res[m][str(n)]
            cells.append((f"{r['median_ms']:.3f}/{r['p95_ms']:.3f}" if r["status"] == "ok" else "tidak terukur").rjust(18))
        print(m.ljust(20) + "".join(cells))
    for m in METHODS:
        for n in NS:
            if res[m][str(n)]["status"] != "ok":
                print(f"  {m} N={n}: {res[m][str(n)]['alasan']}")
    print(f"selesai {out['runtime_s']} s; sha256 {OUT} {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()