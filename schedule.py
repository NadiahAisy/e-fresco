"""Tahap 2 - jadwal lingkungan simulasi

Semua sumber acak lingkungan dibangkitkan DI SINI, sekali, dari seed:
kelas perangkat, client bernilai rendah, sesi perekaman (ON/OFF), mode
aktivitas tiap jendela yang tiba, ketersediaan, keterjangkauan heartbeat,
sesi latensi, dan indeks resampling latensi. Metode seleksi hanya MEMBACA
jadwal ini (common random numbers), sehingga jadwal identik bit-per-bit untuk
semua metode pada seed yang sama.

Prinsip isolasi aliran: setiap aliran mengambil blok uniform berukuran tetap
per client dari SeedSequence(seed, spawn_key=(stream_id, cid)). Parameter
hanya dipakai sebagai ambang terhadap uniform itu. Akibatnya, mengubah
parameter satu proses (mis. peluang tersedia malam hari) tidak menggeser
undian proses lain.

Indeks ronde: t = 0 adalah keadaan awal (buffer awal n0), t = 1..T adalah
ronde FL. Ronde t mencakup [06:00 + 30(t-1) menit, +30 menit).
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass

import numpy as np

SCHEMA = "schedule/v3"
SCHEMA_CORE = "schedule/v2.1"   # skema aliran 1-10; dipakai hash inti (uji isolasi)

# Label UCI HAR (0-based): 0 WALK, 1 UP, 2 DOWN, 3 SIT, 4 STAND, 5 LAY
N_LABELS = 6
MODE_CLASSES = {"sed": (3, 5), "low": (4,), "dyn": (0, 1, 2)}
SINGLE_CLASS_LABEL = 5          # client "satu kelas": hanya LAY (penghuni terbaring)
CLASS_NAMES = ("wearable", "room_hub", "caregiver_pc")
LV_NONE, LV_SPARSE, LV_SINGLE = 0, 1, 2

# Kunci aliran tetap. JANGAN mengubah nomor yang sudah ada; tambah di akhir.
STREAM_ID = {
    "class": 1, "low_value": 2, "wear": 3, "pi_on": 4, "mode": 5,
    "avail": 6, "report": 7, "lat_session": 8, "lat_idx": 9,
    "subclass": 10,
    "device_factor": 11, "cost_noise": 12,     # v3, Tahap 3
    "subjects": 13,                            # variasi N: subset subjek acak per seed
}

DEFAULT_CONFIG = {
    "schema": SCHEMA,
    "n_clients": 21,
    "rounds": 144,                    # 3 hari x 48 ronde
    "round_minutes": 30,
    "day_start_hour": 6,              # ronde 1 dimulai 06:00
    "night_start_hour": 22,           # malam: [22:00, 06:00)
    "night_end_hour": 6,
    # Komposisi intensitas Barber et al. 2015 (ActiGraph, penghuni panti),
    # dipetakan ke postur UCI sebagai ASUMSI: sed->SIT/LAY, low->STAND, dyn->jalan/tangga
    "mode_share": {"sed": 0.79, "low": 0.14, "dyn": 0.07},
    "rho": 0.9,                       # cadangan anggaran rilis
    "k_per_on_round": 2,              # jendela berlabel per ronde ON
    "n0": 2,                          # buffer awal (t = 0)
    "pi_on_range": [0.3, 0.7],        # proporsi stasioner ON siang hari, per client (asumsi)
    "mean_on_rounds": 4.0,            # rata-rata panjang episode ON (asumsi)
    "low_value_frac": 0.2,
    "sparse_pi_on": 0.05,
    "class_counts": {"wearable": 11, "room_hub": 5, "caregiver_pc": 5},
    "class_block": 4,                 # ukuran blok stratifikasi menurut B_i
    "wearable_avail_night": 0.9,      # mengisi daya malam hari (asumsi)
    "wearable_avail_day_off": 0.1,    # siang, sedang tidak merekam (asumsi)
    "hub_avail": 1.0,
    "pc_avail": 0.9,                  # proporsi stasioner tersedia (asumsi)
    "pc_mean_off_rounds": 2.0,
    "report_prob": 1.0,              # client terjangkau untuk heartbeat 7.191/7.191 probe Tahap 1 berhasil
    "wearable_sessions": ["primary", "idle_pair_B", "idle_pair_A"],
    "latency_block_rounds": 48,       # ganti sesi wearable tiap satu hari simulasi
}


# --------------------------------------------------------------------------
# Utilitas
# --------------------------------------------------------------------------
def _rng(seed: int, stream: str, cid: int) -> np.random.Generator:
    ss = np.random.SeedSequence(entropy=int(seed), spawn_key=(STREAM_ID[stream], int(cid)))
    return np.random.default_rng(ss)

def _draw_cost_factors(seed: int, cids, T: int):
    """Aliran 11-12 (v3): normal baku mentah, TANPA parameter.
    z_phi[i]    -> faktor perangkat phi_i; diubah di cost_model: exp(s*z - s^2/2)
    z_eps[t, i] -> noise biaya eps_i,t; diubah di cost_model dengan cv kelas
    Setiap (aliran, client) punya SeedSequence sendiri, jadi aliran 1-10 tidak bergeser.
    z_eps ditarik untuk SEMUA (t, i), tidak bergantung seleksi (common random numbers)."""
    N = len(cids)
    z_phi = np.empty(N, dtype=np.float64)
    z_eps = np.empty((T + 1, N), dtype=np.float64)
    for i, cid in enumerate(cids):
        z_phi[i] = _rng(seed, "device_factor", cid).standard_normal()
        z_eps[:, i] = _rng(seed, "cost_noise", cid).standard_normal(T + 1)
    return z_phi, z_eps

def merged_config(overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for k, v in (overrides or {}).items():
        if k not in cfg:
            raise KeyError(f"parameter tidak dikenal: {k}")
        cfg[k] = copy.deepcopy(v)
    return cfg


def round_hours(cfg: dict) -> np.ndarray:
    """Jam mulai tiap ronde, indeks 0..T (indeks 0 diberi jam ronde 1)."""
    T = cfg["rounds"]
    t = np.arange(T + 1)
    start = np.maximum(t - 1, 0) * cfg["round_minutes"] / 60.0
    return (cfg["day_start_hour"] + start) % 24.0


def night_mask(cfg: dict) -> np.ndarray:
    h = round_hours(cfg)
    a, b = cfg["night_start_hour"], cfg["night_end_hour"]
    m = (h >= a) | (h < b) if a > b else (h >= a) & (h < b)
    m[0] = False
    return m


def client_queues(y_train: np.ndarray, subject_train: np.ndarray, n_clients: int,
                  seed=None):
    """Client = subjek train. Bila n_clients = semua subjek (21) atau seed None:
    subjek terkecil ke-i, seperti S6 (jalur lama). Bila n_clients lebih kecil dan
    seed diberikan: n_clients subjek dipilih acak per seed (aliran 'subjects'),
    lalu diurutkan. Mengembalikan subjek dan antrean baris per mode."""
    all_s = np.unique(subject_train)
    if len(all_s) < n_clients:
        raise ValueError("subjek train kurang dari n_clients")
    if seed is not None and n_clients < len(all_s):
        subjects = np.sort(_rng(seed, "subjects", 0).choice(all_s, n_clients, replace=False))
    else:
        subjects = all_s[:n_clients]
    rows_all = np.arange(len(y_train))
    queues = []
    for s in subjects:
        rows = rows_all[subject_train == s]
        yy = y_train[rows]
        q = {m: rows[np.isin(yy, c)] for m, c in MODE_CLASSES.items()}
        q["single"] = rows[yy == SINGLE_CLASS_LABEL]
        q["by_label"] = {lab: rows[yy == lab] for lab in range(N_LABELS)}
        queues.append(q)
    return subjects, queues


def release_budget(q: dict, share: dict, rho: float) -> int:
    caps = [len(q[m]) / share[m] for m in share if share[m] > 0]
    return int(np.floor(rho * min(caps)))


def _stratified_classes(B_ref: np.ndarray, cfg: dict, seed: int) -> np.ndarray:
    """Kelas perangkat terstratifikasi menurut B_i: urutkan client menurut B_i,
    susun label kelas secara berselang sesuai proporsi, lalu acak di dalam blok."""
    N = len(B_ref)
    counts = cfg["class_counts"]
    if sum(counts.values()) != N:
        raise ValueError("jumlah class_counts harus sama dengan n_clients")
    # urutan label berselang: posisi (j + 0.5) / count_c
    keys = []
    for ci, c in enumerate(CLASS_NAMES):
        for j in range(counts[c]):
            keys.append(((j + 0.5) / counts[c], ci))
    pattern = np.array([ci for _, ci in sorted(keys)], dtype=np.int8)
    order = np.lexsort((np.arange(N), B_ref))          # B_i naik, seri -> cid
    rng = _rng(seed, "class", 0)
    blk = cfg["class_block"]
    labels = pattern.copy()
    for s in range(0, N, blk):
        labels[s:s + blk] = labels[s:s + blk][rng.permutation(len(labels[s:s + blk]))]
    out = np.empty(N, dtype=np.int8)
    out[order] = labels
    return out


# --------------------------------------------------------------------------
# Jadwal
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Schedule:
    seed: int
    config: dict
    subjects: np.ndarray        # [N] subjek UCI tiap client
    device_class: np.ndarray    # [N] indeks ke CLASS_NAMES
    low_value: np.ndarray       # [N] LV_NONE / LV_SPARSE / LV_SINGLE
    budget: np.ndarray          # [N] B_i
    pi_on: np.ndarray           # [N]
    night: np.ndarray           # [T+1]
    on: np.ndarray              # [T+1, N] sesi perekaman
    arrivals: np.ndarray        # [T+1, N] jendela tiba pada ronde t
    n: np.ndarray               # [T+1, N] ukuran buffer setelah kedatangan ronde t
    hist: np.ndarray            # [T+1, N, 6] histogram label buffer
    avail: np.ndarray           # [T+1, N] layak dilatih
    report: np.ndarray          # [T+1, N] terjangkau untuk heartbeat
    lat_session: np.ndarray     # [T+1, N] indeks sesi latensi (-1 di t=0)
    lat_idx: np.ndarray         # [T+1, N] indeks ke trace sesi tsb (-1 di t=0)
    release_rows: tuple         # per client: baris UCI menurut urutan tiba
    exhaust_events: np.ndarray  # [N] undian yang menghasilkan 0 karena stok mode habis
    budget_round: np.ndarray    # [N] ronde saat B_i tercapai (-1 = tidak tercapai)
    z_phi: np.ndarray           # [N] normal baku, aliran 11 (faktor perangkat)
    z_eps: np.ndarray           # [T+1, N] normal baku, aliran 12 (noise biaya); baris t=0 tidak dipakai
    sha256_core: str            # hash aliran 1-10 dengan skema v2.1 (harus = hash v2.1)
    sha256: str

    @property
    def N(self) -> int:
        return len(self.subjects)

    @property
    def T(self) -> int:
        return self.config["rounds"]

    def buffer_rows(self, i: int, t: int) -> np.ndarray:
        """Baris UCI di buffer client indeks i (0-based) pada ronde t."""
        return self.release_rows[i][: self.n[t, i]]

    def latency_ms(self, i: int, t: int, traces: dict) -> float:
        cls = CLASS_NAMES[self.device_class[i]]
        tags = session_tags(self.config, cls)
        tr = traces[cls][tags[self.lat_session[t, i]]]
        return float(tr[self.lat_idx[t, i]])


def session_tags(cfg: dict, cls: str) -> list:
    return list(cfg["wearable_sessions"]) if cls == "wearable" else ["primary"]


def load_latency_traces(calibration: dict, cfg: dict) -> dict:
    """{kelas: {tag: np.ndarray trace_ms}} dari calibration.json v2."""
    out = {}
    for cls in CLASS_NAMES:
        entries = {e["tag"]: e for e in calibration["classes"][cls]["latency"]}
        out[cls] = {}
        for tag in session_tags(cfg, cls):
            if tag not in entries:
                raise KeyError(f"sesi latensi {cls}/{tag} tidak ada di kalibrasi")
            tr = np.asarray(entries[tag]["trace_ms"], dtype=np.float64)
            if tr.ndim != 1 or len(tr) == 0 or not np.all(np.isfinite(tr)):
                raise ValueError(f"trace {cls}/{tag} tidak valid")
            out[cls][tag] = tr
    return out


def _hash(cfg: dict, seed: int, trace_lens: dict, arrays: list, rows: tuple) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({"config": cfg, "seed": int(seed), "trace_lens": trace_lens},
                        sort_keys=True).encode())
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype.str).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    for r in rows:
        h.update(np.ascontiguousarray(r, dtype="<i8").tobytes())
        h.update(b"|")
    return h.hexdigest()


def build_schedule(y_train, subject_train, traces: dict, seed: int,
                   overrides: dict | None = None) -> Schedule:
    cfg = merged_config(overrides)
    N, T = cfg["n_clients"], cfg["rounds"]
    y_train = np.asarray(y_train).astype(np.int64)
    subject_train = np.asarray(subject_train).astype(np.int64)
    if y_train.min() < 0 or y_train.max() >= N_LABELS:
        raise ValueError("label harus 0..5 (sudah digeser -1)")
    share = {m: float(v) for m, v in cfg["mode_share"].items()}
    if abs(sum(share.values()) - 1.0) > 1e-9:
        raise ValueError("mode_share harus berjumlah 1")

    subjects, queues = client_queues(y_train, subject_train, N, seed)
    # Stratifikasi kelas memakai B_i pada komposisi DEFAULT, supaya penetapan
    # kelas tidak ikut berubah saat komposisi/rho divariasikan (sensitivitas).
    ref_share = DEFAULT_CONFIG["mode_share"]
    B_ref = np.array([release_budget(q, ref_share, DEFAULT_CONFIG["rho"]) for q in queues])
    night = night_mask(cfg)

    # 1) kelas perangkat (terstratifikasi B_i)
    device_class = _stratified_classes(B_ref, cfg, seed)

    # 2) client bernilai rendah
    m_lv = int(round(cfg["low_value_frac"] * N))
    perm = _rng(seed, "low_value", 0).permutation(N)
    low_value = np.zeros(N, dtype=np.int8)
    n_sparse = (m_lv + 1) // 2
    low_value[perm[:n_sparse]] = LV_SPARSE
    low_value[perm[n_sparse:m_lv]] = LV_SINGLE

    budget = np.empty(N, dtype=np.int64)
    pi_on = np.empty(N)
    on = np.zeros((T + 1, N), dtype=bool)
    arrivals = np.zeros((T + 1, N), dtype=np.int64)
    n = np.zeros((T + 1, N), dtype=np.int64)
    hist = np.zeros((T + 1, N, N_LABELS), dtype=np.int64)
    avail = np.zeros((T + 1, N), dtype=bool)
    report = np.zeros((T + 1, N), dtype=bool)
    lat_session = np.full((T + 1, N), -1, dtype=np.int16)
    lat_idx = np.full((T + 1, N), -1, dtype=np.int32)
    exhaust = np.zeros(N, dtype=np.int64)
    budget_round = np.full(N, -1, dtype=np.int64)
    release_rows = []

    k, n0 = cfg["k_per_on_round"], cfg["n0"]
    kmax = max(k, n0)
    L_on = cfg["mean_on_rounds"]
    modes = list(share.keys())
    cum_share = np.cumsum([share[m] for m in modes])
    trace_lens = {c: {tag: int(len(v)) for tag, v in traces[c].items()} for c in traces}

    for i in range(N):
        cid = i + 1
        cls = CLASS_NAMES[device_class[i]]
        q = queues[i]

        # --- proporsi ON dan rantai Markov sesi perekaman (siang saja)
        u_pi = _rng(seed, "pi_on", cid).random()
        lo, hi = cfg["pi_on_range"]
        p = lo + (hi - lo) * u_pi
        if low_value[i] == LV_SPARSE:
            p = cfg["sparse_pi_on"]
        pi_on[i] = p
        p10 = 1.0 / L_on
        p01 = min(1.0, p / (1.0 - p) / L_on)
        u_w = _rng(seed, "wear", cid).random(T + 1)
        state = False
        for t in range(1, T + 1):
            if night[t]:
                state = False
            elif t == 1 or night[t - 1]:
                state = u_w[t] < p          # pagi: undi dari stasioner
            else:
                state = (u_w[t] >= p10) if state else (u_w[t] < p01)
            on[t, i] = state

        # --- kedatangan data
        if low_value[i] == LV_SINGLE:
            sh_names, sh_cum = ["single"], np.array([1.0])
            mode_labels = {"single": [SINGLE_CLASS_LABEL]}
            B = int(np.floor(cfg["rho"] * len(q["single"])))
        else:
            sh_names, sh_cum = modes, cum_share
            mode_labels = {m: list(MODE_CLASSES[m]) for m in modes}
            B = release_budget(q, share, cfg["rho"])
        lab_cum = {}
        for m, labs in mode_labels.items():
            stock = np.array([len(q["by_label"][lab]) for lab in labs], dtype=float)
            lab_cum[m] = np.cumsum(stock / stock.sum()) if stock.sum() > 0 else None
        budget[i] = B
        ptr = {lab: 0 for lab in range(N_LABELS)}
        u_m = _rng(seed, "mode", cid).random((T + 1, kmax))
        u_c = _rng(seed, "subclass", cid).random((T + 1, kmax))
        released = []
        cum = 0
        for t in range(0, T + 1):
            want = n0 if t == 0 else (k if on[t, i] else 0)
            got = 0
            for j in range(want):
                if cum >= B:
                    break
                m = sh_names[int(np.searchsorted(sh_cum, u_m[t, j], side="right"))]
                if lab_cum[m] is None:
                    exhaust[i] += 1
                    continue
                labs = mode_labels[m]
                lab = labs[min(int(np.searchsorted(lab_cum[m], u_c[t, j], side="right")),
                               len(labs) - 1)]
                qlab = q["by_label"][lab]
                if ptr[lab] >= len(qlab):
                    exhaust[i] += 1
                    continue
                row = int(qlab[ptr[lab]])
                ptr[lab] += 1
                released.append(row)
                hist[t, i, y_train[row]] += 1
                cum += 1
                got += 1
                if cum == B:
                    budget_round[i] = t
            arrivals[t, i] = got
            n[t, i] = cum
        hist[:, i, :] = np.cumsum(hist[:, i, :], axis=0)
        release_rows.append(np.asarray(released, dtype=np.int64))

        # --- ketersediaan
        u_a = _rng(seed, "avail", cid).random(T + 1)
        if cls == "wearable":
            for t in range(1, T + 1):
                if on[t, i]:
                    avail[t, i] = False
                elif night[t]:
                    avail[t, i] = u_a[t] < cfg["wearable_avail_night"]
                else:
                    avail[t, i] = u_a[t] < cfg["wearable_avail_day_off"]
        elif cls == "room_hub":
            avail[1:, i] = u_a[1:] < cfg["hub_avail"]
        else:
            a = cfg["pc_avail"]
            p01_pc = 1.0 / cfg["pc_mean_off_rounds"]
            p10_pc = min(1.0, (1.0 - a) / a * p01_pc) if a > 0 else 1.0
            st = u_a[1] < a
            avail[1, i] = st
            for t in range(2, T + 1):
                st = (u_a[t] >= p10_pc) if st else (u_a[t] < p01_pc)
                avail[t, i] = st

        # --- keterjangkauan heartbeat
        u_r = _rng(seed, "report", cid).random(T + 1)
        report[1:, i] = u_r[1:] < cfg["report_prob"]

        # --- latensi: sesi per blok, indeks i.i.d. di dalam sesi
        tags = session_tags(cfg, cls)
        blk = cfg["latency_block_rounds"]
        n_blocks = (T + blk - 1) // blk
        u_s = _rng(seed, "lat_session", cid).random(n_blocks)
        u_i = _rng(seed, "lat_idx", cid).random(T + 1)
        for t in range(1, T + 1):
            s_idx = min(int(u_s[(t - 1) // blk] * len(tags)), len(tags) - 1)
            L = trace_lens[cls][tags[s_idx]]
            lat_session[t, i] = s_idx
            lat_idx[t, i] = min(int(u_i[t] * L), L - 1)

    arrays = [subjects, device_class, low_value, budget, pi_on, night, on, arrivals,
              n, hist, avail, report, lat_session, lat_idx, exhaust, budget_round]
    rows = tuple(release_rows)
    cids = np.arange(1, N + 1, dtype=np.int64)
    sha_core = _hash({**cfg, "schema": SCHEMA_CORE}, seed, trace_lens, arrays, rows)
    z_phi, z_eps = _draw_cost_factors(seed, cids, cfg["rounds"])
    sha = _hash(cfg, seed, trace_lens, arrays + [z_phi, z_eps], rows)
    for a in arrays + list(rows) + [z_phi, z_eps]:
        a.setflags(write=False)
    return Schedule(seed=int(seed), config=cfg, subjects=subjects,
                    device_class=device_class, low_value=low_value, budget=budget,
                    pi_on=pi_on, night=night, on=on, arrivals=arrivals, n=n,
                    hist=hist, avail=avail, report=report, lat_session=lat_session,
                    lat_idx=lat_idx, release_rows=rows, exhaust_events=exhaust,
                    budget_round=budget_round, z_phi=z_phi, z_eps=z_eps,
                    sha256_core=sha_core, sha256=sha)