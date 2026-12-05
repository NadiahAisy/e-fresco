"""rd_s6_analisis.py - SPEC 9.28/9.29: analisis validasi perangkat S6 dan pengali biaya S7.
Membaca rd_s6_raw/eval_*.json.gz (bukan percobaan), log HWiNFO laptop, dan log Termux ponsel.
Log dibaca dengan analyze_power.load_hwinfo/load_termux (sinyal sama dengan kalibrasi).
Pemakaian: py rd_s6_analisis.py --hwinfo LOG.CSV [LOG2.CSV ...] --termux LOG.csv [LOG2.csv ...]
Dijalankan di laptop (zona waktu sama dengan ponsel)."""
import argparse
import gzip
import hashlib
import json
from datetime import datetime

import numpy as np
import pandas as pd

import analyze_power as ap
import fl_loop as fl
import konfirmasi as kf
import metrik as mt
import rd_server as rs
import sensitivitas as sv
from schedule import CLASS_NAMES

OUT = "rd_s6_analisis.json"
TRIM_HEAD, TRIM_TAIL = 15.0, 5.0
P_RPI4 = rs.P_NET_W["room_hub"]
_trap = getattr(np, "trapezoid", None) or np.trapz


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def lokal(epoch):
    return pd.Timestamp(datetime.fromtimestamp(float(epoch)))


def gabung(paths, loader):
    return pd.concat([loader(p)[0] for p in paths]).sort_values("ts").reset_index(drop=True)


def energi_bersih(d, marks_dev):
    m = {x["tag"]: lokal(x["wall_dev"]) for x in marks_dev}
    i1 = ap.window(d, m["idle_awal_mulai"], m["run_mulai"], TRIM_HEAD, TRIM_TAIL)
    i2 = ap.window(d, m["run_selesai"], m["idle_akhir_selesai"], TRIM_HEAD, TRIM_TAIL)
    run = ap.window(d, m["run_mulai"], m["run_selesai"], 0.0, 0.0)
    if len(i1) < 5 or len(i2) < 5 or len(run) < 2:
        raise SystemExit(f"BERHENTI: sampel log kurang (idle {len(i1)}/{len(i2)}, run {len(run)})")
    p_idle = float(pd.concat([i1, i2])["p_w"].median())
    t = (run["ts"] - run["ts"].iloc[0]).dt.total_seconds().to_numpy()
    e = float(_trap(run["p_w"].to_numpy() - p_idle, t))
    return {"p_idle_w": p_idle, "p_run_median_w": float(run["p_w"].median()), "e_net_j": e,
            "n_idle": int(len(i1) + len(i2)), "n_run": int(len(run)), "durasi_s": float(t[-1])}


def main():
    ag = argparse.ArgumentParser(description="analisis S6")
    ag.add_argument("--hwinfo", nargs="+", required=True)
    ag.add_argument("--termux", nargs="+", required=True)
    a = ag.parse_args()
    if kf.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    lap, hp = gabung(a.hwinfo, ap.load_hwinfo), gabung(a.termux, ap.load_termux)
    cfg = kf.load_config()
    files = sorted(p for p in rs.RD_DIR.glob("eval_*.json.gz"))
    if not files:
        raise SystemExit(f"BERHENTI: tidak ada eval_*.json.gz di {rs.RD_DIR}")
    cache, runs = {}, []
    r_t = {c: [] for c in CLASS_NAMES}
    r_l = {c: [] for c in CLASS_NAMES}
    r_e = {c: [] for c in CLASS_NAMES}
    for p in files:
        d = json.loads(gzip.decompress(p.read_bytes()))
        meta, r = d["meta"], d["run"]
        if meta["percobaan"]:
            continue
        seed, k = int(meta["seed"]), int(meta["k"])
        if seed not in cache:
            dd = rs.siapkan(seed)
            cm = fl.CostModel(dd["sc"], dd["cal"], dd["traces"], fl.LOCAL_EPOCHS, sigma_phi=0.05)
            ctx = sv.fresh_ctx(seed, dd["sc"], cfg, {"e_bar": meta["e_bar"]}, dd["X_tr"], dd["y"],
                               dd["subj"], dd["X_te"], dd["y_te"])
            cache[seed] = (dd, cm, ctx)
        dd, cm, ctx0 = cache[seed]
        if dd["sc"].sha256 != meta["schedule_sha256"]:
            raise SystemExit(f"BERHENTI: jadwal {p.name} tidak cocok")
        ctx = dict(ctx0, budget=int(dd["sc"].T) * float(meta["e_bar"]))
        met = mt.run_metrics(r, ctx["acc0"], ctx["tau"], ctx["budget"], ctx["N"])
        url_cls = {u: c for c, u in meta["urls"].items()}
        e_ukur, e_model = {}, {}
        for c in CLASS_NAMES:
            part = [x for x in meta["log"] if x["cls"] == c]
            e_model[c] = float(sum(cm.energy[x["t"], x["i"]] for x in part))
            if c == "room_hub":
                e_ukur[c] = {"e_net_j": float(sum(x["train_time_s"] for x in part) * P_RPI4),
                             "sumber": "waktu terukur x 0,925 W (asumsi)"}
            else:
                mk = [m for m in meta["marks"] if url_cls[m["url"]] == c]
                e_ukur[c] = energi_bersih(lap if c == "caregiver_pc" else hp, mk)
                e_ukur[c]["sumber"] = ("HWiNFO CPU Package Power" if c == "caregiver_pc"
                                       else "Termux voltage x current_average")
            if e_model[c] > 0:
                r_e[c].append(e_ukur[c]["e_net_j"] / e_model[c])
            for x in part:
                r_t[c].append(x["train_time_s"] / float(cm.train_time[x["t"], x["i"]]))
                r_l[c].append(x["latency_ms"] / float(cm.latency_ms[x["t"], x["i"]]))
        rounds = r["rounds"]
        a_avail = [max(x["queues"]["a_avail"]) for x in rounds
                   if x.get("queues") and "a_avail" in x["queues"]]
        hb = sum(h["bytes_up"] + h["bytes_down"] for h in meta["hb_log"])
        E_ukur = float(sum(v["e_net_j"] for v in e_ukur.values()))
        runs.append({
            "berkas": p.name, "sha16": sha16(p), "seed": seed, "k": k, "T": int(r["num_rounds"]),
            "e_bar": meta["e_bar"], "a_bar": meta["a_bar"], "budget_j": ctx["budget"],
            "acc_acuan": ctx["acc_acuan"], "tau": ctx["tau"], "metrics": met,
            "select_ms_median": float(np.median([x["select_ms"] for x in rounds])),
            "hb_bytes_per_ronde": hb / max(int(r["num_rounds"]), 1),
            "umur_tunggu_maks": max(a_avail) if a_avail else None,
            "energi_server_j": met["energy_total"], "energi_ukur_j": E_ukur,
            "overshoot_server": met["energy_total"] / ctx["budget"] - 1,
            "overshoot_ukur": E_ukur / ctx["budget"] - 1,
            "energi_per_perangkat": e_ukur, "energi_model_per_perangkat": e_model})

    kriteria = {}
    for k in rs.K_S6:
        rk = [x for x in runs if x["k"] == k]
        kriteria[k] = {
            "jumlah_run": len(rk), "seed": sorted(x["seed"] for x in rk),
            "K1_semua_selesai_144": all(x["T"] == 144 for x in rk) and len(rk) == len(rs.SEEDS_EVAL),
            "K2_median_select_ms": [x["select_ms_median"] for x in rk],
            "K2_lolos_lt_10ms": all(x["select_ms_median"] < 10 for x in rk),
            "K3_hb_bytes_per_ronde": [x["hb_bytes_per_ronde"] for x in rk],
            "K4_seed_capai_target": int(sum(x["metrics"]["m1"]["reached"] for x in rk)),
            "K4_lolos_ge_4": int(sum(x["metrics"]["m1"]["reached"] for x in rk)) >= 4,
            "K5_overshoot_server": [x["overshoot_server"] for x in rk],
            "K5_overshoot_ukur": [x["overshoot_ukur"] for x in rk],
            "K6_jain": [x["metrics"]["jain"] for x in rk],
            "K6_umur_tunggu_maks": [x["umur_tunggu_maks"] for x in rk],
            "K6_a_bar": [x["a_bar"] for x in rk]}
    med = lambda v: float(np.median(v)) if v else None
    pengali = {c: {"waktu": med(r_t[c]), "latensi": med(r_l[c]),
                   "energi": med(r_t[c]) if c == "room_hub" else med(r_e[c])} for c in CLASS_NAMES}
    res = {"spec": "9.28/9.29", "git_head": kf.git("rev-parse", "HEAD"),
           "log_sha16": {p: sha16(p) for p in a.hwinfo + a.termux},
           "runs": runs, "kriteria": kriteria, "pengali_s7": pengali,
           "catatan": "pengali energi room_hub = pengali waktu (asumsi 9.29)"}
    text = json.dumps(res, ensure_ascii=False, indent=1, default=kf._np)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    for k, v in kriteria.items():
        print(f"K={k}: run {v['jumlah_run']}  K1 {v['K1_semua_selesai_144']}  K2 {v['K2_lolos_lt_10ms']}"
              f"  K4 {v['K4_seed_capai_target']}/5")
    print("pengali S7:", json.dumps(pengali))
    print(f"sha256 {OUT} {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()