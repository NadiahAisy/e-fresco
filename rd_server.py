"""rd_server.py - server validasi perangkat S6 (SPEC 9.28): satu perangkat = satu klien.

Menjalankan fl_loop.run_federation yang SAMA dengan simulasi (fl_loop.py tidak diubah).
Selama run, tiga nama di namespace fl_loop diganti proksi:
  SoftmaxLinear.train_local       -> dikirim ke perangkat klien (rd_klien.py)
  CostModel.observe/round_time_s  -> dari pengukuran
  ServerState.heartbeat           -> pertukaran pesan nyata, lalu versi asli
Selektor, antrean, FedAvg, evaluasi: kode asli.
Energi per partisipasi = waktu latih terukur x daya bersih kalibrasi kelas (P_NET_W).
Energi per run diukur terpisah (HWiNFO di laptop, Termux di ponsel); penanda waktu
diambil dari jam masing-masing perangkat (/mark, wall_start, wall_end).

Contoh (di RPi 5):
  pilot : python3 rd_server.py --metode random_selection --seed 43 --k 2 \
              --wearable http://IP_PONSEL:8770 --room_hub http://IP_RPI4:8770 \
              --caregiver_pc http://IP_LAPTOP:8770
  eval  : python3 rd_server.py --metode fresco --seed 2000 --k 2 --e_bar E --a_bar A \
              --wearable ... --room_hub ... --caregiver_pc ...
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import fl_loop as fl
import konfirmasi as kf
import rd_klien as rk
from inputs import load_inputs
from schedule import CLASS_NAMES, build_schedule, load_latency_traces, merged_config

ROOT = Path(__file__).resolve().parent
RD_DIR = ROOT / "rd_s6_raw"
SEEDS_PILOT = (43, 44, 45)
SEEDS_EVAL = (2000, 2001, 2002, 2003, 2004)
K_S6 = (1, 2)
SCHED_S6 = {"n_clients": 3, "class_counts": {"wearable": 1, "room_hub": 1, "caregiver_pc": 1}}
# Daya bersih kalibrasi (calibration.json): ponsel dan laptop terukur; RPi 4 asumsi literatur.
P_NET_W = {"wearable": 0.4298252399999998, "room_hub": 0.925, "caregiver_pc": 6.352499999999999}
IDLE_S = 60.0
SERVER_FILES = ("fl_loop.py", "baselines.py", "schedule.py", "cost_model.py",
                "server_state.py", "model.py", "simulation.py", "rd_server.py")
_ORIG = {"SoftmaxLinear": fl.SoftmaxLinear, "CostModel": fl.CostModel,
         "ServerState": fl.ServerState}


class _Ctx:
    pass


CTX = _Ctx()


class RDModel(_ORIG["SoftmaxLinear"]):
    def train_local(self, X, y, epochs, batch_size, learning_rate, seed):
        t, i = divmod(int(seed) - CTX.seed, 1000)
        rows = CTX.sc.buffer_rows(i, t)
        if X.shape[0] != rows.size or not np.array_equal(X, CTX.X_tr[rows]):
            raise RuntimeError(f"baris klien {i} ronde {t} tidak cocok dengan jadwal")
        out, rtt, up, dn = rk.post(CTX.url_of[i], "/train", {
            "t": t, "i": i, "rows": rows, "epochs": int(epochs),
            "batch_size": int(batch_size), "learning_rate": float(learning_rate),
            "seed": int(seed), "params": rk.params_to_json(self.get_parameters())})
        self.set_parameters(rk.params_from_json(out["params"]))
        tr = float(out["train_time_s"])
        hms = float(out["handler_ms"])
        lat = rtt - hms
        cls = CLASS_NAMES[CTX.sc.device_class[i]]
        CTX.obs[(t, i)] = {"energy_j": tr * P_NET_W[cls], "latency_ms": lat,
                           "train_time_s": tr}
        CTX.log.append({"t": t, "i": i, "cls": cls, "rows": int(rows.size),
                        "train_time_s": tr, "rtt_ms": rtt, "handler_ms": hms,
                        "latency_ms": lat, "bytes_up": up, "bytes_down": dn,
                        "wall_start_dev": float(out["wall_start"]),
                        "wall_end_dev": float(out["wall_end"])})
        return out["info"]


class RDCost(_ORIG["CostModel"]):
    def observe(self, t, i):
        if t < 1:
            raise ValueError("tidak ada pelatihan pada t = 0")
        return dict(CTX.obs[(int(t), int(i))])

    def round_time_s(self, t, selected):
        sel = [int(i) for i in selected]
        if not sel:
            return 0.0
        return float(max(CTX.obs[(int(t), i)]["train_time_s"]
                         + CTX.obs[(int(t), i)]["latency_ms"] / 1000.0 for i in sel))


class RDState(_ORIG["ServerState"]):
    def heartbeat(self, t, report, n):
        rep, nn = np.asarray(report, dtype=bool), np.asarray(n)
        for url, ids in CTX.ids_of_url.items():
            cl = [{"id": int(i), "n": int(nn[i])} for i in ids if rep[i]]
            out, rtt, up, dn = rk.post(url, "/heartbeat", {"t": int(t), "clients": cl})
            if sorted(out["ack"]) != sorted(c["id"] for c in cl):
                raise RuntimeError(f"ack heartbeat tidak cocok: {url} t={t}")
            CTX.hb_log.append({"t": int(t), "url": url, "n_clients": len(cl),
                               "rtt_ms": rtt, "bytes_up": up, "bytes_down": dn})
        return super().heartbeat(t, report, n)


@contextlib.contextmanager
def terpasang():
    fl.SoftmaxLinear, fl.CostModel, fl.ServerState = RDModel, RDCost, RDState
    try:
        yield
    finally:
        for k, v in _ORIG.items():
            setattr(fl, k, v)


def siapkan(seed):
    y, subj, cal = load_inputs(kf.DATA, kf.CALIB)
    X_tr, X_te, y_te = fl.load_arrays(kf.DATA, y, subj)
    y = np.asarray(y, dtype=np.int64)
    traces = load_latency_traces(cal, merged_config())
    sc = build_schedule(y, subj, traces, seed, dict(SCHED_S6))
    return {"y": y, "subj": subj, "cal": cal, "X_tr": X_tr, "X_te": X_te,
            "y_te": y_te, "traces": traces, "sc": sc}


def sapa(urls, seed, X_tr, y):
    mine = {"core": rk.core_hashes(ROOT), "data": rk.data_sha(X_tr, y)}
    res = {}
    for url in sorted(set(urls.values())):
        out, rtt, _, _ = rk.post(url, "/hello", {"seed": int(seed)})
        if out["core"] != mine["core"]:
            raise SystemExit(f"BERHENTI: hash kode {url} {out['core']} != {mine['core']}")
        if out["data"] != mine["data"]:
            raise SystemExit(f"BERHENTI: hash data {url} {out['data']} != {mine['data']}")
        res[url] = {k: out[k] for k in ("label", "core", "data", "platform",
                                        "python", "numpy")}
        res[url]["rtt_ms"] = rtt
    return res, mine


def tandai(urls, tag, marks):
    for url in sorted(set(urls.values())):
        out, rtt, _, _ = rk.post(url, "/mark", {"tag": tag})
        marks.append({"tag": tag, "url": url, "label": out["label"],
                      "wall_dev": float(out["wall"]), "wall_srv": time.time(), "rtt_ms": rtt})


def jalankan(method, seed, urls, k, e_bar=None, a_bar=None, num_rounds=None,
             idle_s=IDLE_S, data=None):
    d = data if data is not None else siapkan(seed)
    sc = d["sc"]
    names = [CLASS_NAMES[c] for c in sc.device_class]
    if sorted(names) != sorted(SCHED_S6["class_counts"]):
        raise SystemExit(f"BERHENTI: komposisi klien {names} bukan satu per kelas")
    missing = sorted(set(names) - set(urls))
    if missing:
        raise SystemExit(f"BERHENTI: url kelas tidak ada: {missing}")
    cfg = kf.load_config()
    c = dict(cfg)
    if kf.is_fresco(method):
        if e_bar is None or a_bar is None:
            raise SystemExit("BERHENTI: fresco membutuhkan --e_bar dan --a_bar (SPEC 9.28)")
        c["e_bar"], c["a_bar"] = float(e_bar), float(a_bar)
    fac = kf.factories(d["cal"], d["traces"], c)
    if method not in fac:
        raise SystemExit(f"BERHENTI: metode {method} tidak ada; tersedia: {sorted(fac)}")
    nf = int(cfg["n_min"]) if kf.is_fresco(method) else 1
    hello, mine = sapa(urls, seed, d["X_tr"], d["y"])
    CTX.seed, CTX.sc, CTX.X_tr = int(seed), sc, d["X_tr"]
    CTX.url_of = [urls[nm] for nm in names]
    CTX.ids_of_url = {}
    for i, u in enumerate(CTX.url_of):
        CTX.ids_of_url.setdefault(u, []).append(i)
    CTX.obs, CTX.log, CTX.hb_log = {}, [], []
    marks = []
    tandai(urls, "idle_awal_mulai", marks)
    time.sleep(idle_s)
    tandai(urls, "run_mulai", marks)
    w0 = time.time()
    with terpasang():
        r = fl.run_federation(fac[method](), sc, d["cal"], d["traces"], d["X_tr"], d["y"],
                              d["subj"], d["X_te"], d["y_te"], seed=seed, n_floor=nf,
                              num_rounds=num_rounds, k=int(k))
    w1 = time.time()
    tandai(urls, "run_selesai", marks)
    time.sleep(idle_s)
    tandai(urls, "idle_akhir_selesai", marks)
    meta = {"spec": "9.28", "metode": method, "seed": int(seed), "k": int(k), "n_floor": nf,
            "sched": SCHED_S6, "subjects": np.asarray(sc.subjects).tolist(),
            "device_class": [CLASS_NAMES[c_] for c_ in sc.device_class],
            "e_bar": c["e_bar"] if kf.is_fresco(method) else None,
            "a_bar": c["a_bar"] if kf.is_fresco(method) else None,
            "p_net_w": P_NET_W, "idle_s": float(idle_s), "marks": marks,
            "urls": urls, "hello": hello, "server_core": mine["core"], "data_sha": mine["data"],
            "server_files": {f: rk.file_sha(ROOT / f) for f in SERVER_FILES},
            "log": CTX.log, "hb_log": CTX.hb_log, "wall_mulai": w0, "wall_selesai": w1,
            "server_platform": platform.platform(), "python": sys.version.split()[0],
            "numpy": np.__version__, "schedule_sha256": sc.sha256}
    return r, meta


def gerbang_acak(sc, seed, rounds, k, n_floor=1):
    """Seleksi random_selection = seleksi dari jadwal + rng (seed, t)."""
    sel, bad = fl.RandomSelection(), []
    for rd in rounds:
        t = int(rd["t"])
        elig = np.flatnonzero(sc.avail[t] & sc.report[t] & (sc.n[t] >= n_floor))
        exp = []
        if elig.size:
            view = fl.ServerView(t=t, seed=int(seed), eligible=elig, k=int(k),
                                 rng=np.random.default_rng([seed, t, fl.SELECT_STREAM]),
                                 server=None, device_class=sc.device_class)
            exp = sorted(int(x) for x in sel.select(view))
        if exp != list(rd["selected"]):
            bad.append(t)
    return bad


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser(description="server validasi perangkat S6")
    ap.add_argument("--metode", required=True, choices=["fresco", "random_selection"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--k", type=int, required=True, choices=list(K_S6))
    ap.add_argument("--e_bar", type=float, default=None)
    ap.add_argument("--a_bar", type=float, default=None)
    ap.add_argument("--wearable", required=True)
    ap.add_argument("--room_hub", required=True)
    ap.add_argument("--caregiver_pc", required=True)
    ap.add_argument("--ronde", type=int, default=None)
    ap.add_argument("--idle", type=float, default=IDLE_S)
    ap.add_argument("--percobaan", action="store_true",
                    help="run percobaan (diberi awalan percobaan_, tidak dipakai di analisis)")
    a = ap.parse_args()
    if not a.percobaan:
        if a.metode == "random_selection" and a.seed not in SEEDS_PILOT:
            raise SystemExit("BERHENTI: random_selection hanya untuk pilot seed 43-45")
        if a.metode == "fresco" and a.seed not in SEEDS_EVAL:
            raise SystemExit("BERHENTI: fresco hanya untuk evaluasi seed 2000-2004")
        if a.ronde is not None or a.idle != IDLE_S:
            raise SystemExit("BERHENTI: run resmi harus ronde penuh dan idle 60 s")
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit("BERHENTI: ada berkas terlacak belum di-commit:\n" + dirty)
    urls = {"wearable": a.wearable, "room_hub": a.room_hub, "caregiver_pc": a.caregiver_pc}
    r, meta = jalankan(a.metode, a.seed, urls, a.k, a.e_bar, a.a_bar,
                       num_rounds=a.ronde, idle_s=a.idle)
    meta["git_head"] = git("rev-parse", "HEAD")
    meta["percobaan"] = bool(a.percobaan)
    bad = None
    if a.metode == "random_selection":
        bad = gerbang_acak(siapkan(a.seed)["sc"], a.seed, r["rounds"], a.k)
    meta["gerbang_acak_gagal"] = bad
    RD_DIR.mkdir(exist_ok=True)
    tag = "percobaan_" if a.percobaan else ""
    jenis = "pilot" if a.seed in SEEDS_PILOT else "eval"
    out = RD_DIR / f"{tag}{jenis}_{a.metode}_s{a.seed}_N3_K{a.k}_T{r['num_rounds']}.json.gz"
    if out.exists():
        raise SystemExit(f"BERHENTI: {out.name} sudah ada; tidak ditimpa")
    blob = gzip.compress(json.dumps({"meta": meta, "run": r}, default=rk._np)
                         .encode("utf-8"), mtime=0)
    out.write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()[:16]
    gb = "-" if bad is None else ("OK" if not bad else f"GAGAL({len(bad)} ronde)")
    E = sum(x["round_energy_j"] for x in r["rounds"])
    print(f"RINGKAS: {jenis} {a.metode} s{a.seed} K={a.k} T={r['num_rounds']} gerbang={gb} "
          f"E={E:.4f}J acc_akhir={r['rounds'][-1]['accuracy']:.4f} "
          f"durasi={meta['wall_selesai'] - meta['wall_mulai']:.0f}s "
          f"berkas={out.name} sha={sha}")


if __name__ == "__main__":
    main()