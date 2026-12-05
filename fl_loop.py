"""fl_loop.py - loop simulasi FL Tahap 4 (SPEC 9, 9.12; protokol bersama SPEC 5).

Urutan per ronde t = 1..T:
  heartbeat (bila metode memakainya) -> kelayakan -> seleksi -> latih lokal
  -> observasi biaya -> FedAvg berbobot n_i(t) -> evaluasi.
Selektor hanya menerima ServerView (tanpa CostModel/Schedule), kecuali oracle=True.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

import dataset
from cost_model import CostModel, class_params
from model import SoftmaxLinear
from schedule import CLASS_NAMES, Schedule
from server_state import ServerState
from simulation import (
    LEARNING_RATE,
    LOCAL_BATCH_SIZE,
    LOCAL_EPOCHS,
    aggregate_fedavg,
    copy_parameters,
)

SELECT_STREAM = 900
NUM_CLASSES = 6


# ------------------------------------------------------------------ data
def load_arrays(uci_dir, y_train_ref, subject_train_ref):
    """X_train, X_test, y_test dari dataset.load_uci_har (tanpa prapemrosesan tambahan).
    Memastikan urutan baris sama dengan inputs.load_inputs."""
    X_tr, y_tr, s_tr, X_te, y_te, _ = dataset.load_uci_har(Path(uci_dir))
    if not (np.array_equal(y_tr, y_train_ref)
            and np.array_equal(s_tr, subject_train_ref)):
        raise ValueError("urutan y/subjek load_uci_har != load_inputs")
    return X_tr, X_te, y_te


def resident_eval_rows(sc: Schedule, subject_train) -> list:
    """SPEC 9.5/9.5a: baris subjek yang tidak pernah dirilis sampai T, dikurangi tetangga
    langsung (urutan berkas, subjek sama) dari baris yang dirilis."""
    subject_train = np.asarray(subject_train)
    released = np.zeros(subject_train.size, dtype=bool)
    out = []
    for i in range(sc.N):
        rows = np.flatnonzero(subject_train == sc.subjects[i])
        released[:] = False
        released[sc.release_rows[i]] = True
        rel = released[rows]
        near = np.zeros_like(rel)
        near[1:] |= rel[:-1]
        near[:-1] |= rel[1:]
        out.append(rows[~rel & ~near])
    return out


# ------------------------------------------------------------- tampilan
@dataclass(frozen=True)
class ServerView:
    """Semua yang boleh dilihat selektor pada ronde t."""
    t: int
    seed: int                     # seed federasi (bukan ground truth)
    eligible: np.ndarray          # indeks client layak (berbasis 0, naik)
    k: int
    rng: np.random.Generator      # kunci (seed, t, SELECT_STREAM)
    server: ServerState
    device_class: np.ndarray      # metadata kelas perangkat (diketahui server)
    cost: Optional[CostModel] = None   # hanya untuk selektor orakel


# ------------------------------------------------------------- selektor
class NoSelection:
    name = "no_selection"
    uses_heartbeat = False
    oracle = False
    respects_k = False

    def select(self, view: ServerView):
        return view.eligible.tolist()


class RandomSelection:
    name = "random_selection"
    uses_heartbeat = False
    oracle = False
    respects_k = True

    def select(self, view: ServerView):
        m = min(view.k, view.eligible.size)
        return view.rng.choice(view.eligible, size=m, replace=False).tolist()


# ---------------------------------------------------------------- metrik
def class_metrics(y_true, y_pred):
    """Akurasi per kelas (recall) dan macro-F1 (presisi 0 bila kelas tidak pernah diprediksi)."""
    acc_c = np.full(NUM_CLASSES, np.nan)
    f1 = np.zeros(NUM_CLASSES)
    for c in range(NUM_CLASSES):
        tp = np.sum((y_pred == c) & (y_true == c))
        n_pred = np.sum(y_pred == c)
        n_true = np.sum(y_true == c)
        if n_true:
            acc_c[c] = tp / n_true
        prec = tp / n_pred if n_pred else 0.0
        rec = tp / n_true if n_true else 0.0
        f1[c] = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return acc_c, float(f1.mean())


def _pick(d: dict, idx):
    return {k: np.asarray(v, dtype=np.float64)[idx].tolist() for k, v in d.items()}


# ------------------------------------------------------------------ loop
def run_federation(selector, sc: Schedule, calibration: dict, traces: dict,
                   X_train, y_train, subject_train, X_test, y_test, *,
                   seed: int, k: int = 5, num_rounds: Optional[int] = None,
                   epochs: int = LOCAL_EPOCHS, sigma_phi: float = 0.05,
                   phi_on_time: bool = True, n_floor: int = 1,
                   probe: Optional[Callable] = None) -> dict:
    T = sc.T if num_rounds is None else int(num_rounds)
    if not 1 <= T <= sc.T:
        raise ValueError(f"num_rounds harus 1..{sc.T}")
    N = sc.N

    cost = CostModel(sc, calibration, traces, epochs,
                     sigma_phi=sigma_phi, phi_on_time=phi_on_time)
    p = class_params(calibration)
    names = [CLASS_NAMES[c] for c in sc.device_class]
    server = ServerState(e_nominal=[p[c]["e"] for c in names],
                         cv=[p[c]["cv"] for c in names], epochs=epochs)

    res_rows = resident_eval_rows(sc, subject_train)
    res_idx = np.concatenate(res_rows)
    res_split = np.cumsum([r.size for r in res_rows])[:-1]
    X_res, y_res = X_train[res_idx], y_train[res_idx]

    global_model = SoftmaxLinear(seed=seed)
    local_model = SoftmaxLinear(seed=seed)
    params = copy_parameters(global_model.get_parameters())

    last_part = np.full(N, -1, dtype=np.int64)
    a_avail = np.zeros(N, dtype=np.int64)
    h = hashlib.sha256()
    rounds = []

    for t in range(1, T + 1):
        if selector.uses_heartbeat:
            server.heartbeat(t, sc.report[t], sc.n[t])

        elig_mask = sc.avail[t] & sc.report[t] & (sc.n[t] >= n_floor)
        eligible = np.flatnonzero(elig_mask)
        eligible.setflags(write=False)
        view = ServerView(t=t, seed=int(seed), eligible=eligible, k=k,
                  rng=np.random.default_rng([seed, t, SELECT_STREAM]),
                  server=server, device_class=sc.device_class,
                  cost=cost if selector.oracle else None)

        # usia yang dilihat keputusan (sebelum seleksi)
        age_wall = np.where(last_part >= 0, t - last_part, -1)
        age_avail = np.where(last_part >= 0, a_avail, -1)

        probe_out = probe(t, copy_parameters(params), eligible) if probe else None

        t0 = time.perf_counter()
        chosen = selector.select(view) if eligible.size else []
        select_ms = (time.perf_counter() - t0) * 1000.0

        sel = np.array(sorted(int(i) for i in chosen), dtype=np.int64)
        if np.unique(sel).size != sel.size or not np.all(elig_mask[sel]):
            raise RuntimeError(f"{selector.name}: seleksi tidak sah pada t={t}")
        if selector.respects_k and sel.size > min(k, eligible.size):
            raise RuntimeError(f"{selector.name}: melebihi K pada t={t}")

        est_e = _pick(server.energy_estimates(), sel)
        est_l = _pick(server.latency_estimates(), sel)

        updates, part = [], []
        for i in sel.tolist():
            rows = sc.buffer_rows(i, t)
            local_model.set_parameters(copy_parameters(params))
            info = local_model.train_local(
                X_train[rows], y_train[rows], epochs=epochs,
                batch_size=LOCAL_BATCH_SIZE, learning_rate=LEARNING_RATE,
                seed=seed + 1000 * t + i)
            obs = cost.observe(t, i)
            ell = float(info["loss_rms_first_epoch"])
            server.observe(t, i, int(rows.size), float(obs["energy_j"]),
                           float(obs["latency_ms"]), ell)
            updates.append({"client_id": i + 1,
                            "parameters": copy_parameters(local_model.get_parameters()),
                            "num_samples": int(rows.size)})
            part.append({"i": i, "num_samples": int(rows.size),
                         "energy_j": float(obs["energy_j"]),
                         "energy_expected_j": float(cost.energy_expected[t, i]),
                         "latency_ms": float(obs["latency_ms"]),
                         "train_time_s": float(obs["train_time_s"]),
                         "ell": ell,
                         "mean_epoch_loss": float(info["mean_epoch_loss"])})

        if updates:
            params = aggregate_fedavg(updates)
            global_model.set_parameters(copy_parameters(params))

        if hasattr(selector, "after_round"):
            selector.after_round(view, sel, part)

        # pembaruan usia (C1-C3 dengan kelayakan dasar)
        sel_mask = np.zeros(N, dtype=bool)
        sel_mask[sel] = True
        a_avail[elig_mask & (last_part >= 0) & ~sel_mask] += 1
        a_avail[sel_mask] = 1
        last_part[sel_mask] = t

        # evaluasi
        ev = global_model.evaluate(X_test, y_test)
        y_pred = np.asarray(global_model.predict(X_test))
        if not np.isclose(float(ev["accuracy"]), float(np.mean(y_pred == y_test))):
            raise RuntimeError("evaluate() dan predict() tidak konsisten")
        acc_c, mf1 = class_metrics(y_test, y_pred)
        hit = np.asarray(global_model.predict(X_res)) == y_res
        acc_res = [float(s.mean()) if s.size else float("nan")
                   for s in np.split(hit, res_split)]

        h.update(np.int64(t).tobytes())
        h.update(sel.tobytes())
        for key in sorted(params):
            h.update(np.ascontiguousarray(params[key]).tobytes())

        rounds.append({
            "t": t,
            "skipped": bool(sel.size == 0),
            "eligible": eligible.tolist(),
            "short_of_k": bool(eligible.size < k),
            "selected": sel.tolist(),
            "participants": part,
            "round_energy_j": float(sum(x["energy_j"] for x in part)),
            "round_time_s": float(cost.round_time_s(t, sel.tolist())) if sel.size else 0.0,
            "est_energy_pre": est_e,
            "est_latency_pre": est_l,
            "age_wall_pre": age_wall.tolist(),
            "age_avail_pre": age_avail.tolist(),
            "accuracy": float(ev["accuracy"]),
            "loss": float(ev["loss"]),
            "macro_f1": mf1,
            "acc_per_class": acc_c.tolist(),
            "acc_resident": acc_res,
            "queues": selector.queues() if hasattr(selector, "queues") else None,
            "hb_msgs": int(server.hb_msgs),
            "hb_bytes": int(server.hb_bytes),
            "select_ms": select_ms,
            "probe": probe_out,
        })

    return {
        "method": selector.name,
        "seed": int(seed),
        "k": int(k),
        "num_rounds": T,
        "schedule_sha256": sc.sha256,
        "resident_rows": [int(r.size) for r in res_rows],
        "hash": h.hexdigest(),
        "rounds": rounds,
        "final_parameters": copy_parameters(params),
    }