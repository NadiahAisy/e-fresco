"""waktu_tunggu.py - SPEC 9.38(a), R2.3: metrik waktu tunggu dari berkas mentah yang sudah ada.
Tidak menjalankan federasi. age_avail_pre = jumlah ronde eligible sejak terakhir dilatih (1 sesudah
dilatih, +1 tiap ronde eligible tidak terpilih); age_wall_pre = ronde jam-dinding sejak terakhir dilatih;
-1 = belum pernah dilatih (tidak dihitung). Keluaran: waktu_tunggu.json."""
import gzip
import hashlib
import json
import os

import numpy as np

import baselines as bl
from inputs import load_inputs
from schedule import CLASS_NAMES, build_schedule, load_latency_traces, merged_config

OUT = "waktu_tunggu.json"
SEEDS = list(range(2000, 2030))
BOOT_KEY = 9381
SUMBER = {   # nama blok -> (berkas ringkas, folder mentah, override jadwal, metode)
    "utama": ("konfirmasi_val.json", "konfirmasi_val_raw", {},
              ["fresco", "fresco_tanpa_Z", "fresco_Z_frek", "random_selection", "energy_only_cs",
               "latency_only_cs", "fixed_weight_cs", "adaptive_weight", "rpow_d10", "oort", "yang_aou",
               "no_selection"]),
    "utama_r22": ("konfirmasi_r22.json", "konfirmasi_r22_raw", {}, ["oldest_energy", "wics", "eacs_fl"]),
    # c2_E0.6 hanya menjalankan fresco (9.20); metode lain tidak bergantung pada e_bar dan identik dengan blok utama
    "c2_E0.6": ("sens_val_c2_E0.6.json", os.path.join("sensitivitas_val_raw", "c2_E0.6"), {}, ["fresco"]),
    "d3_wearable0.7": ("sens_val_d3_wearable0.7.json", os.path.join("sensitivitas_val_raw", "d3_wearable0.7"),
                       {"wearable_avail_night": 0.7},
                       ["fresco", "fresco_tanpa_Z", "random_selection", "energy_only_cs", "oort", "rpow_d10", "yang_aou"]),
}


def run_metrics(rounds, cls, a_bar):
    sel_w, ex, wall_max, el_max = [], [], 0, 0
    pernah = np.zeros(len(cls), dtype=bool)
    lewat = np.zeros(len(cls), dtype=bool)
    per_cls = {c: {"sel": [], "ex": []} for c in range(3)}
    for x in rounds:
        a = np.asarray(x["age_avail_pre"])
        w = np.asarray(x["age_wall_pre"])
        el = np.asarray(x["eligible"], dtype=np.int64)
        tr = a >= 1
        pernah |= tr
        if np.any(tr):
            wall_max = max(wall_max, int(w[tr].max()))
        e_tr = el[tr[el]] if el.size else el
        if e_tr.size:
            el_max = max(el_max, int(a[e_tr].max()))
            over = a[e_tr] > a_bar
            ex += over.tolist()
            lewat[e_tr[over]] = True
            for i, o in zip(e_tr, over):
                per_cls[int(cls[i])]["ex"].append(bool(o))
        for i in x["selected"]:
            if a[i] >= 1:
                sel_w.append(int(a[i]))
                per_cls[int(cls[i])]["sel"].append(int(a[i]))
    sw = np.asarray(sel_w, dtype=float)
    out = {"w_sel_median": float(np.median(sw)) if sw.size else None,
           "w_sel_p90": float(np.percentile(sw, 90)) if sw.size else None,
           "w_sel_max": float(sw.max()) if sw.size else None,
           "frac_clientround_over": float(np.mean(ex)) if ex else 0.0,
           "frac_client_over": float(lewat[pernah].mean()) if pernah.any() else 0.0,
           "max_eligible_wait": el_max, "max_wall_wait": wall_max, "per_kelas": {}}
    for c in range(3):
        s = np.asarray(per_cls[c]["sel"], dtype=float)
        out["per_kelas"][CLASS_NAMES[c]] = {
            "w_sel_p90": float(np.percentile(s, 90)) if s.size else None,
            "w_sel_max": float(s.max()) if s.size else None,
            "frac_clientround_over": float(np.mean(per_cls[c]["ex"])) if per_cls[c]["ex"] else 0.0}
    return out


def ci_median(v, key):
    v = np.asarray([x for x in v if x is not None], dtype=float)
    if not v.size:
        return None
    rng = np.random.default_rng([BOOT_KEY, key])
    b = np.median(v[rng.integers(0, v.size, size=(10000, v.size))], axis=1)
    return {"median": float(np.median(v)), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"BERHENTI: {OUT} sudah ada.")
    _eb, a_bar = bl.load_fresco_params()
    y, subj, cal = load_inputs(r"data\UCI HAR Dataset", "calibration.json")
    traces = load_latency_traces(cal, merged_config())
    res = {"spec": "9.38a", "a_bar": a_bar, "blok": {}}
    KEYS = ["w_sel_median", "w_sel_p90", "w_sel_max", "frac_clientround_over", "frac_client_over",
            "max_eligible_wait", "max_wall_wait"]
    for blok, (ring, raw, ov, methods) in SUMBER.items():
        J = json.load(open(ring, encoding="utf-8"))
        cls = {s: build_schedule(y, subj, traces, s, dict(ov)).device_class for s in SEEDS}
        per = {}
        for m in methods:
            rows = []
            for rec in J["runs"][m]:
                p = os.path.join(raw, f"{m}__{rec['seed']}.json.gz")
                r = json.loads(gzip.decompress(open(p, "rb").read()))
                if r["hash"] != rec["hash"]:
                    raise SystemExit(f"BERHENTI: hash {p} tidak cocok")
                rows.append(run_metrics(r["rounds"], cls[rec["seed"]], a_bar))
            per[m] = {"per_seed": rows,
                      "ringkas": {k: ci_median([x[k] for x in rows], j) for j, k in enumerate(KEYS)},
                      "per_kelas": {c: {k: ci_median([x["per_kelas"][c][k] for x in rows], 100 + j)
                                        for j, k in enumerate(["w_sel_p90", "w_sel_max", "frac_clientround_over"])}
                                    for c in CLASS_NAMES}}
        res["blok"][blok] = per
        print(f"\n=== {blok}   (median atas 30 seed; target tunggu a_bar = {a_bar:.3f})")
        print(f"{'metode':18s} W_sel med  p90  maks   %clientronde>a_bar  %client>a_bar  tunggu eligible maks  jam-dinding maks")
        for m, d in per.items():
            r = d["ringkas"]
            g = lambda k: r[k]["median"] if r[k] else float("nan")
            print(f"{m:18s} {g('w_sel_median'):6.1f} {g('w_sel_p90'):5.1f} {g('w_sel_max'):5.1f}   "
                  f"{100 * g('frac_clientround_over'):8.1f}%        {100 * g('frac_client_over'):6.1f}%      "
                  f"{g('max_eligible_wait'):8.1f}            {g('max_wall_wait'):8.1f}")
        print("  per kelas (p90 W_sel / %clientronde>a_bar):")
        for m, d in per.items():
            print(f"  {m:18s} " + "  ".join(
                f"{c} {d['per_kelas'][c]['w_sel_p90']['median'] if d['per_kelas'][c]['w_sel_p90'] else float('nan'):.1f}"
                f"/{100 * (d['per_kelas'][c]['frac_clientround_over']['median'] if d['per_kelas'][c]['frac_clientround_over'] else 0):.1f}%"
                for c in CLASS_NAMES))
    text = json.dumps(res, ensure_ascii=False, indent=1)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"sha256 {OUT} {hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
