"""analisis_sensitivitas.py - Tahap 7.4 (SPEC 9.20f): analisis faktor sensitivitas; hasil sekunder.
Logika uji = analisis.evaluate (setting utama) tanpa perubahan."""
import hashlib
import json
import platform

import numpy as np

import analisis as an
import konfirmasi as kf
from konfirmasi import UTAMA

KONF = ("konfirmasi.json", "c5a73e3fb65c929e")
OVER = ("overhead_n.json", "0c928033986f4ec3")
OUT = "analisis_sensitivitas.json"
SENS = {"b_repro": "798099b735fcadc8", "c1_A2.0": "e35860cf3807dd3e", "c1_A1.2": "dac4abc94e2d47ad",
        "c2_E0.6": "a50a852516a1ccdb", "c2_E1.0": "8b79de1399d915a2", "c3_yang_a0": "28bff0efaab7dda2",
        "c4_rpow_rerata": "0b28e113749c565a", "c5_slot_q2": "578763c088b5d387",
        "d1_sigma0.10": "9b31e5997ef323eb", "d3_wearable0.7": "edab528d9b7a306b",
        "d2_K3": "756deec94b570de0", "d2_K8": "8c0c05738e6a2d56"}
FAMILY = {"c1_A2.0": UTAMA, "c1_A1.2": UTAMA, "c2_E0.6": UTAMA, "c2_E1.0": UTAMA,
          "c3_yang_a0": ["yang_aou_a0"], "c4_rpow_rerata": ["rpow_d10_rerata"],
          "c5_slot_q2": ["fresco_slot_q2"],
          "d1_sigma0.10": UTAMA, "d3_wearable0.7": UTAMA, "d2_K3": UTAMA, "d2_K8": UTAMA}
UTAMA_N_918 = 8


def sha16_lf(raw):
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()[:16]


def load(path, sha):
    raw = open(path, "rb").read()
    if sha16_lf(raw) != sha:
        raise SystemExit(f"BERHENTI: hash {path} != {sha}")
    return json.loads(raw)


def merge(K, S):
    """Metode dari faktor menimpa konfirmasi; seeds_ctx selalu dari faktor (anggaran B')."""
    runs = {m: K["runs"][m] for m in K["methods"]}
    runs.update(S["runs"])
    ctx = S["seeds_ctx"]
    seeds = [c["seed"] for c in ctx]
    for m, rs in runs.items():
        if [r["seed"] for r in rs] != seeds:
            raise SystemExit(f"BERHENTI: seed {m} tidak sejajar dengan seeds_ctx faktor")
    return {"runs": runs, "seeds_ctx": ctx}


def fresco_budget(data):
    r, q, acc = [], [], []
    for rec, ctx in zip(data["runs"]["fresco"], data["seeds_ctx"]):
        E, B = float(np.sum(rec["round_energy"])), float(ctx["budget"])
        r.append((E - B) / B)
        q.append(float(rec["queues"]["Q_T"]) / float(ctx["T"]))
        acc.append(float(rec["metrics"]["acc_final"]))
    m = lambda v: float(np.median(v))
    return {"r_median": m(r), "r_min": float(min(r)), "r_max": float(max(r)),
            "q_T_median": m(q), "acc_final_median": m(acc)}


def judge_block(data, fam):
    comps, jud, dom = an.evaluate(data, *an.SETTINGS["utama"], fam)
    n = int(sum(v["unggul"] for v in jud.values()))
    return {"family": fam, "family_size": len(fam), "unggul_n": n, "dominan": bool(dom),
            "tidak_unggul": [x for x in fam if not jud[x]["unggul"]],
            "comparisons": comps, "judgement": jud}


def main():
    if kf.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    head = kf.git("rev-parse", "HEAD")
    K = load(*KONF)
    b = load("sens_b_repro.json", SENS["b_repro"])
    if not b["extra"]["repro"]["ok"]:
        raise SystemExit("BERHENTI: b_repro tidak lolos")

    base = judge_block({"runs": K["runs"], "seeds_ctx": K["seeds_ctx"]}, UTAMA)
    if base["unggul_n"] != UTAMA_N_918:
        raise SystemExit(f"BERHENTI: hitung ulang utama {base['unggul_n']}/9 != 9.18 ({UTAMA_N_918}/9)")
    base["fresco_budget"] = fresco_budget({"runs": K["runs"], "seeds_ctx": K["seeds_ctx"]})

    res = {"spec": "9.20f", "git_head": head, "python": platform.python_version(),
           "input_sha16": {KONF[0]: KONF[1], OVER[0]: OVER[1],
                           **{f"sens_{f}.json": h for f, h in SENS.items()}},
           "utama": base, "faktor": {}}
    for f, fam in FAMILY.items():
        S = load(f"sens_{f}.json", SENS[f])
        data = merge(K, S)
        blk = judge_block(data, fam)
        blk.update({"params": S["params"], "extra": S["extra"], "fresco_budget": fresco_budget(data)})
        res["faktor"][f] = blk
    res["overhead"] = load(*OVER)["results"]

    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)

    print(f"{'faktor':16s} unggul  dominan  FRESCO r med  q_T med  acc akhir  tidak unggul atas")
    rows = [("UTAMA (9.18)", base)] + list(res["faktor"].items())
    for f, blk in rows:
        fb = blk["fresco_budget"]
        print(f"{f:16s} {blk['unggul_n']:2d}/{blk['family_size']:<2d}  {str(blk['dominan']):7s}  "
              f"{fb['r_median'] * 100:+7.1f}%    {fb['q_T_median']:6.3f}   {fb['acc_final_median']:.4f}   "
              f"{', '.join(blk['tidak_unggul']) or '-'}")
    for f in ("c2_E0.6", "c2_E1.0", "d2_K3", "d2_K8"):
        ex = res["faktor"][f]["extra"]
        feas = ex.get("feasibility") or ex.get("derivation")
        print(f"  kelayakan {f}: E_min < e_bar = {feas['feasible_E_min_lt_e_bar']}")
    print(f"sha256 {OUT} {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()