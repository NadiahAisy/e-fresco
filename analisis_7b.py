"""analisis_7b.py - Tahap 7.0b (SPEC 9.19 dan 9.19j): anggaran, antrean, waktu pelampauan.
PASCA-HASIL, deskriptif, tanpa run baru. Membaca konfirmasi.json, analisis_konfirmasi.json,
dan berkas mentah konfirmasi (raw_sha16 dicocokkan)."""
import gzip
import hashlib
import json
import os
import platform
import subprocess

import numpy as np

from konfirmasi import RAW_DIR
from schedule import merged_config, night_mask

IN_K, IN_A, OUT = "konfirmasi.json", "analisis_konfirmasi.json", "analisis_7b.json"
SHA_K, SHA_A = "c5a73e3fb65c929e", "35fcbadc7273a05e"
ROUNDS_PER_DAY = 48          # 30 menit per ronde; hari dihitung dari 06:00
TOL = 1e-9
Q_T_MAX, SLOPE_MAX = 0.05, 0.0   # SPEC 9.19e


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def sha16_lf(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()[:16]


def recompute_q(e_q, e_bar):
    """Q sesudah pembaruan tiap ronde: Q_t = max(Q_{t-1} + e_t/e_bar - 1, 0), Q_0 = 0."""
    q, out = 0.0, []
    for e in e_q:
        q = max(q + e / e_bar - 1.0, 0.0)
        out.append(q)
    return np.asarray(out, dtype=np.float64)


def match_q_log(q_log, q_post):
    """'post' bila log = Q sesudah pembaruan ronde itu, 'pre' bila sebelumnya, None bila tidak cocok."""
    q_log = np.asarray(q_log, dtype=np.float64)
    q_pre = np.concatenate([[0.0], q_post[:-1]])
    for mode, ref in (("post", q_post), ("pre", q_pre)):
        if q_log.shape == ref.shape and np.allclose(q_log, ref, rtol=TOL, atol=1e-12):
            return mode
    return None


def trajectory(e, e_bar):
    """D(t) = sum_{s<=t}(e_s - e_bar); t_star = ronde terakhir dengan D <= 0 (0 bila tidak ada)."""
    D = np.cumsum(np.asarray(e, dtype=np.float64) - e_bar)
    le = np.flatnonzero(D <= 0)
    return {"D_max_j": float(D.max()), "D_T_j": float(D[-1]),
            "t_star": int(le[-1] + 1) if le.size else 0}


def _part(x, pos, tot, m):
    return {"n": int(m.sum()), "x_mean_j": float(x[m].mean()),
            "x_pos_share": float(pos[m].sum() / tot) if tot > 0 else None}


def split_excess(e, e_bar, night):
    """night: bool[T] untuk ronde 1..T. Rata-rata x per ronde dan proporsi sum(x+)."""
    x = np.asarray(e, dtype=np.float64) - e_bar
    pos = np.clip(x, 0.0, None)
    tot = float(pos.sum())
    night = np.asarray(night, dtype=bool)
    day_idx = np.arange(x.size) // ROUNDS_PER_DAY
    out = {"siang": _part(x, pos, tot, ~night), "malam": _part(x, pos, tot, night), "hari": {}}
    for d in range(int(day_idx.max()) + 1):
        out["hari"][str(d + 1)] = _part(x, pos, tot, day_idx == d)
    return out


def ols_slope(y):
    y = np.asarray(y, dtype=np.float64)
    return float(np.polyfit(np.arange(y.size, dtype=np.float64), y, 1)[0])


def summ(v):
    v = np.asarray([a for a in v if a is not None], dtype=np.float64)
    if v.size == 0:
        return None
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


def fresco_row(m, rec, ctx, e, e_bar, night):
    T = int(ctx["T"])
    path = os.path.join(RAW_DIR, f"{m}__{rec['seed']}.json.gz")
    blob = open(path, "rb").read()
    if hashlib.sha256(blob).hexdigest()[:16] != rec["raw_sha16"]:
        raise SystemExit(f"BERHENTI: raw_sha16 tidak cocok: {path}")
    rs = json.loads(gzip.decompress(blob).decode("utf-8"))["rounds"]
    e_raw = np.array([x["round_energy_j"] for x in rs], dtype=np.float64)
    if e_raw.shape != e.shape or not np.allclose(e_raw, e, rtol=1e-12, atol=0.0):
        raise SystemExit(f"BERHENTI: round_energy konfirmasi != mentah ({m}, {rec['seed']})")
    e_q = [sum(p["energy_j"] for p in x["participants"]) for x in rs]
    q_log = [float(x["queues"]["Q"]) for x in rs]
    q_post = recompute_q(e_q, e_bar)
    mode = match_q_log(q_log, q_post)
    if mode is None and m == "fresco":
        raise SystemExit(f"BERHENTI: Q dihitung ulang != Q tercatat (fresco, seed {rec['seed']})")
    E, B = float(e.sum()), float(ctx["budget"])
    r, q_T = (E - B) / B, float(q_post[-1] / T)
    qs = rec["queues"]
    return {"seed": rec["seed"], "r": r, "q_T": q_T, "q_T_minus_r": q_T - r,
            "eq_minus_e_max_abs_j": float(np.max(np.abs(np.asarray(e_q) - e))),
            "q_log_mode": mode, "Q_max_over_T": float(max(q_log) / T),
            "slope_last48": ols_slope(q_log[-ROUNDS_PER_DAY:]),
            "slope_last48_konfirmasi": qs["Q_slope_last48"], "Q_frac_pos": qs["Q_frac_pos"],
            "Z_mean_T": qs["Z_mean_T"], "Z_max": qs["Z_max"],
            "trajectory": trajectory(e, e_bar), "excess": split_excess(e, e_bar, night)}


def summarize_q(rows):
    g = lambda f: [f(x) for x in rows]
    out = {k: summ(g(lambda x, k=k: x[k])) for k in
           ("r", "q_T", "q_T_minus_r", "Q_max_over_T", "slope_last48", "Q_frac_pos", "Z_mean_T", "Z_max")}
    for k in ("D_max_j", "D_T_j", "t_star"):
        out[k] = summ(g(lambda x, k=k: x["trajectory"][k]))
    for p in ("siang", "malam"):
        for k in ("x_mean_j", "x_pos_share"):
            out[f"{p}_{k}"] = summ(g(lambda x, p=p, k=k: x["excess"][p][k]))
    for d in rows[0]["excess"]["hari"]:
        for k in ("x_mean_j", "x_pos_share"):
            out[f"hari{d}_{k}"] = summ(g(lambda x, d=d, k=k: x["excess"]["hari"][d][k]))
    out["q_log_mode"] = sorted({str(x["q_log_mode"]) for x in rows})
    out["identitas_qT_ge_r_dilanggar"] = int(sum(x["q_T"] < x["r"] - 1e-12 for x in rows))
    out["slope_beda_dengan_konfirmasi"] = int(sum(
        abs(x["slope_last48"] - x["slope_last48_konfirmasi"]) > 1e-9 for x in rows))
    return out


def main():
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("BERHENTI: ada berkas terlacak yang belum di-commit.")
    head = git("rev-parse", "HEAD")
    rk, ra = open(IN_K, "rb").read(), open(IN_A, "rb").read()
    if sha16_lf(rk) != SHA_K:
        raise SystemExit("BERHENTI: hash konfirmasi.json berubah")
    if sha16_lf(ra) != SHA_A:
        raise SystemExit("BERHENTI: hash analisis_konfirmasi.json berubah")
    K, A = json.loads(rk), json.loads(ra)
    e_bar = float(K["config"]["e_bar"])

    cfg = merged_config()
    nm = night_mask(cfg)
    for ctx in K["seeds_ctx"]:
        T = int(ctx["T"])
        if T != cfg["rounds"] or nm.size != T + 1:
            raise SystemExit("BERHENTI: T konfirmasi != schedule")
        if abs(ctx["budget"] - T * e_bar) > 1e-12 * max(1.0, ctx["budget"]):
            raise SystemExit("BERHENTI: budget != T * e_bar")
    T = int(K["seeds_ctx"][0]["T"])
    night = nm[1:T + 1].astype(bool)
    if (T, int(night.sum())) != (144, 48):
        raise SystemExit(f"BERHENTI: T={T}, ronde malam={int(night.sum())}; SPEC 9.19 mengharapkan 144/48")

    qmethods = [m for m in K["methods"] if K["runs"][m][0]["queues"] is not None]
    per_seed, metode = {}, {}
    for m in K["methods"]:
        rows = []
        for rec, ctx in zip(K["runs"][m], K["seeds_ctx"]):
            if rec["seed"] != ctx["seed"]:
                raise SystemExit("BERHENTI: urutan seed tidak sejajar")
            e = np.asarray(rec["round_energy"], dtype=np.float64)
            if m in qmethods:
                rows.append(fresco_row(m, rec, ctx, e, e_bar, night))
            else:
                B = float(ctx["budget"])
                rows.append({"seed": rec["seed"], "r": (float(e.sum()) - B) / B})
        per_seed[m] = rows
        metode[m] = summarize_q(rows) if m in qmethods else {"r": summ([x["r"] for x in rows])}

    fz = metode["fresco"]
    ok = fz["q_T"]["median"] <= Q_T_MAX and fz["slope_last48"]["median"] <= SLOPE_MAX
    frasa = ("kendala anggaran rata-rata waktu terpenuhi secara empiris" if ok
             else "mengendalikan energi mendekati anggaran")

    abl = A["ablations"]
    ablasi = {}
    for v in abl["comparisons"]:
        f_rows, v_rows = per_seed["fresco"], per_seed[v]
        d_r = [a["r"] - b["r"] for a, b in zip(f_rows, v_rows)]
        d_q = [a["q_T"] - b["q_T"] for a, b in zip(f_rows, v_rows) if "q_T" in b]
        ablasi[v] = {"judgement": abl["judgement"][v], "comparison": abl["comparisons"][v],
                     "d_r_median_fresco_minus_v": float(np.median(d_r)),
                     "d_qT_median_fresco_minus_v": float(np.median(d_q)) if d_q else None}

    keys_h = ("jain", "n_eff", "select_ms_median", "select_ms_max", "hb_msgs_median", "hb_bytes_median")
    deskriptif = {m: {k: A["descriptive"][m].get(k) for k in keys_h} for m in K["methods"]}

    res = {"spec": "9.19 + 9.19j (PASCA-HASIL, deskriptif)", "git_head": head,
           "python": platform.python_version(), "numpy": np.__version__,
           "input_sha16": {IN_K: SHA_K, IN_A: SHA_A}, "e_bar_j": e_bar, "T": T,
           "ronde_malam": int(night.sum()), "ambang_9_19e": {"q_T": Q_T_MAX, "slope": SLOPE_MAX},
           "frasa_naskah": frasa, "metode": metode, "ablasi": ablasi,
           "deskriptif_9_19h": deskriptif, "per_seed": per_seed}
    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)

    print("fresco: r median %+.4f  q_T median %.4f  slope median %+.4f  mode Q %s"
          % (fz["r"]["median"], fz["q_T"]["median"], fz["slope_last48"]["median"], fz["q_log_mode"]))
    print("identitas q_T >= r dilanggar:", fz["identitas_qT_ge_r_dilanggar"], "seed")
    print("frasa naskah:", frasa)
    print("sha256", OUT, hashlib.sha256(text.encode("utf-8")).hexdigest()[:16])


if __name__ == "__main__":
    main()