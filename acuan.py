"""acuan.py - acuan terpusat per seed (SPEC 5 dan 5.1).
Inti: D_T, lipatan subjek, kurva validasi, pemilihan E*, pelatihan final.
Evaluasi: evaluate_params memakai jalur metrik yang sama dengan fl_loop."""
import hashlib

import numpy as np

import fl_loop as fl
from config import LEARNING_RATE, LOCAL_BATCH_SIZE
from model import SoftmaxLinear

E_MAX = 500
TOL = 0.005          # 0,5 pp [ASUMSI; SPEC 5.1]
N_FOLDS = 3
FOLD_KEY = 5101
N_CLASSES = 6


def d_T_rows(sc, T=None):
    """Gabungan buffer semua client pada ronde T, urut client 0..N-1 (indeks GLOBAL)."""
    T = int(sc.T) if T is None else int(T)
    return np.concatenate([np.asarray(sc.buffer_rows(i, T), dtype=np.int64)
                           for i in range(len(sc.release_rows))])


def d_T_owner(sc, T=None):
    """Indeks client pemilik tiap baris D_T (sejajar dengan d_T_rows)."""
    T = int(sc.T) if T is None else int(T)
    return np.concatenate([np.full(len(sc.buffer_rows(i, T)), i, dtype=np.int64)
                           for i in range(len(sc.release_rows))])


def subject_folds(sc, seed, n_folds=N_FOLDS):
    """Lipatan client (= subjek), terstratifikasi menurut kelas perangkat, dibagi bergiliran."""
    dc = np.asarray(sc.device_class)
    rng = np.random.default_rng([int(seed), FOLD_KEY])
    folds = [[] for _ in range(n_folds)]
    pos = 0
    for c in sorted(np.unique(dc).tolist()):
        for i in rng.permutation(np.flatnonzero(dc == c)):
            folds[pos % n_folds].append(int(i))
            pos += 1
    return [np.array(sorted(f), dtype=np.int64) for f in folds]


def shuffle_seed(seed, T, f, e):
    """SPEC 5.1: f = 0 acuan final, f = 1..n_folds lipatan."""
    return int(seed) + 1000 * (int(T) + 1 + int(f)) + int(e)


def train_epochs(X, y, seed, T, f, e_max, on_epoch=None):
    model = SoftmaxLinear(seed=int(seed))
    for e in range(1, int(e_max) + 1):
        model.train_local(X, y, epochs=1, batch_size=LOCAL_BATCH_SIZE,
                          learning_rate=LEARNING_RATE, seed=shuffle_seed(seed, T, f, e))
        if on_epoch is not None:
            on_epoch(e, model)
    return model


def validation_curves(X_tr, y, sc, seed, e_max=E_MAX, n_folds=N_FOLDS):
    T = int(sc.T)
    rows, owner = d_T_rows(sc, T), d_T_owner(sc, T)
    folds = subject_folds(sc, seed, n_folds)
    acc = np.zeros((n_folds, int(e_max)))
    f1 = np.zeros((n_folds, int(e_max)))
    for k, fold in enumerate(folds, start=1):
        val = np.isin(owner, fold)
        if not val.any() or val.all():
            raise ValueError(f"lipatan {k}: data validasi atau latih kosong")
        Xt, yt = X_tr[rows[~val]], y[rows[~val]]
        Xv, yv = X_tr[rows[val]], y[rows[val]]

        def rec(e, m, k=k, Xv=Xv, yv=yv):
            pred = np.asarray(m.predict(Xv))
            acc[k - 1, e - 1] = float(np.mean(pred == yv))
            f1[k - 1, e - 1] = fl.class_metrics(yv, pred)[1]

        train_epochs(Xt, yt, seed, T, k, e_max, rec)
    return {"folds": folds, "val_acc": acc, "val_f1": f1}


def choose_e_star(mean_acc, tol=TOL):
    """E* = epoch terkecil dengan rerata akurasi >= maks - tol; juga argmaks (sensitivitas)."""
    m = np.asarray(mean_acc, dtype=np.float64)
    e_star = int(np.flatnonzero(m >= m.max() - tol - 1e-12)[0]) + 1
    return e_star, int(np.argmax(m)) + 1


def central_reference(X_tr, y, sc, seed, e_max=E_MAX, tol=TOL, n_folds=N_FOLDS):
    y = np.asarray(y, dtype=np.int64)
    T = int(sc.T)
    rows = d_T_rows(sc, T)
    cv = validation_curves(X_tr, y, sc, seed, e_max, n_folds)
    mean_acc = cv["val_acc"].mean(axis=0)          # rerata TAK berbobot atas lipatan
    e_star, e_argmax = choose_e_star(mean_acc, tol)

    snap = {}

    def keep(e, m):
        if e in (e_star, e_argmax):
            snap[e] = m.get_parameters()

    train_epochs(X_tr[rows], y[rows], seed, T, 0, max(e_star, e_argmax), keep)

    h = hashlib.sha256()
    h.update(rows.tobytes())
    for fold in cv["folds"]:
        h.update(fold.tobytes())
    h.update(cv["val_acc"].tobytes())
    h.update(np.array([e_star, e_argmax], dtype=np.int64).tobytes())
    for e in (e_star, e_argmax):
        h.update(snap[e]["W"].tobytes())
        h.update(snap[e]["b"].tobytes())

    return {"seed": int(seed), "T": T, "n_rows": int(rows.size),
            "class_counts": np.bincount(y[rows], minlength=N_CLASSES).tolist(),
            "rows_sha16": hashlib.sha256(rows.tobytes()).hexdigest()[:16],
            "folds": [f.tolist() for f in cv["folds"]],
            "val_acc": cv["val_acc"], "val_f1": cv["val_f1"], "mean_val_acc": mean_acc,
            "e_star": e_star, "e_argmax": e_argmax,
            "params": snap[e_star], "params_argmax": snap[e_argmax],
            "hash": h.hexdigest()}


def evaluate_params(params, X_te, y_te, X_tr, y, sc, subject_train):
    """Metrik dengan jalur yang SAMA dengan run_federation (fl_loop 140-143, 223-230):
    akurasi dan loss (evaluate), macro-F1 dan akurasi per kelas (class_metrics),
    akurasi per penghuni pada resident_eval_rows (9.5a)."""
    m = SoftmaxLinear(seed=0)
    m.set_parameters(params)
    ev = m.evaluate(X_te, y_te)
    y_pred = np.asarray(m.predict(X_te))
    acc_c, mf1 = fl.class_metrics(y_te, y_pred)
    res_rows = fl.resident_eval_rows(sc, subject_train)
    res_idx = np.concatenate(res_rows)
    res_split = np.cumsum([r.size for r in res_rows])[:-1]
    y = np.asarray(y)
    hit = np.asarray(m.predict(X_tr[res_idx])) == y[res_idx]
    acc_res = [float(s.mean()) if s.size else float("nan") for s in np.split(hit, res_split)]
    return {"accuracy": float(ev["accuracy"]), "loss": float(ev["loss"]), "macro_f1": mf1,
            "acc_per_class": acc_c.tolist(), "acc_resident": acc_res}
