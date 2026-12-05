"""rd_param_s6.py - SPEC 9.28: e_bar dan a_bar untuk validasi perangkat S6.
e_bar = E_FACTOR (0,8) x median atas seed pilot dari median energi per ronde (ronde 1..T;
ronde tanpa klien layak = 0) pada run pilot random_selection di perangkat, sama dengan
definisi param_fresco.random_rounds. a_bar = turunan param_fresco (sensitivitas.derive_params)
dengan jadwal N = 3 dan K yang sama.
Pemakaian: py rd_param_s6.py --k 2"""
import argparse
import gzip
import hashlib
import json

import numpy as np

import konfirmasi as kf
import param_fresco as pf
import sensitivitas as sv
from rd_server import RD_DIR, SCHED_S6, SEEDS_PILOT


def main():
    ap = argparse.ArgumentParser(description="e_bar dan a_bar S6")
    ap.add_argument("--k", type=int, required=True, choices=[1, 2])
    a = ap.parse_args()
    med, berkas = [], {}
    for s in SEEDS_PILOT:
        p = RD_DIR / f"pilot_random_selection_s{s}_N3_K{a.k}_T144.json.gz"
        blob = p.read_bytes()
        d = json.loads(gzip.decompress(blob))
        if d["meta"]["percobaan"] or d["meta"]["gerbang_acak_gagal"]:
            raise SystemExit(f"BERHENTI: {p.name} percobaan atau gerbang acak gagal")
        e = [float(x["round_energy_j"]) for x in d["run"]["rounds"]]
        if len(e) != 144:
            raise SystemExit(f"BERHENTI: {p.name} tidak 144 ronde")
        med.append(float(np.median(e)))
        berkas[p.name] = hashlib.sha256(blob).hexdigest()[:16]
    e_bar = pf.E_FACTOR * float(np.median(med))
    y, subj, cal = kf.load_inputs(kf.DATA, kf.CALIB)
    traces = kf.load_latency_traces(cal, kf.merged_config())
    dk = sv.derive_params(a.k, np.asarray(y, dtype=np.int64), subj, cal, traces, sched=SCHED_S6)
    out = {"spec": "9.28", "k": a.k, "sched": SCHED_S6, "pilot_files_sha16": berkas,
           "pilot_median_round_energy_j": med, "e_factor": pf.E_FACTOR, "e_bar": e_bar,
           "a_factor": pf.A_FACTOR, "a_bar": dk["a_bar"], "derive_params_sim": dk}
    path = f"rd_param_s6_K{a.k}.json"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(f"K={a.k}  e_bar={e_bar:.6f} J  a_bar={dk['a_bar']:.4f}  -> {path}")


if __name__ == "__main__":
    main()