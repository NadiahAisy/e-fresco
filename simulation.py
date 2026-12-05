
"""
simulation.py

Mesin simulasi Federated Learning (FL) untuk penelitian
pemilihan klien adaptif pada Edge-IoT.

Metrik:
- Estimated computational energy (J)
- Communication latency (ms)
- Local training time (s)
- Round completion time (s)
- Global loss dan global accuracy

Metodologi:
- Dataset UCI HAR menggunakan partisi dari dataset.py.
- Model Softmax Linear.
- Agregasi FedAvg berbobot jumlah sampel.
- Availability disimulasikan secara reproducible.
- Energi merupakan estimasi komputasi, bukan pengukuran langsung.
- Latensi menggunakan L_sim = 2 * M_bits / B_bps.
- Warm-up ronde pertama memilih semua klien online.
- no_selection memilih semua klien online pada setiap ronde.
- Klien offline tidak boleh dipilih.
- Profil hanya diperbarui untuk klien yang berpartisipasi.
- Ronde tanpa klien terpilih dilewati tanpa memperbarui model.
- Mode iid mempertahankan perilaku simulasi lama.
- Mode persistent menggunakan profil perangkat tetap per klien.
- Regime dinamis mengubah kondisi latensi dan daya secara bergantian.
"""

import copy
import csv
import random
import time
from pathlib import Path

import numpy as np

from config import (
    RANDOM_SEED,
    NUM_FEATURES,
    NUM_CLASSES,
    LOCAL_EPOCHS,
    LOCAL_BATCH_SIZE,
    LEARNING_RATE,
    NUM_ROUNDS,
    DEFAULT_NUM_CLIENTS,
    DEFAULT_TOP_K,
    REFERENCE_CPU_POWER_WATTS,
    CPU_UTILIZATION_RANGE,
    WORKLOAD_TIME_FACTORS,
    NETWORK_PROFILES,
    MODEL_SIZE_BYTES,
    PROB_TIDAK_TERSEDIA_DEFAULT,
    SPEED_RANGE,
    POWER_RANGE_WATTS,
    SEC_PER_SAMPLE_EPOCH,
    NOISE_RHO,
    NOISE_SIGMA,
    REGIME_PERIOD,
    REGIME_FRAC,
    LATENCY_SHOCK,
    POWER_SHOCK,
)

from model import SoftmaxLinear
from dataset import select_candidate_clients
from client_selection import select_clients


VALID_METHODS = {
    "no_selection",
    "random_selection",
    "energy_only",
    "latency_only",
    "fixed_weight",
    "adaptive_weight",
    "adaptive_weight_disp",
    "adaptive_weight_utility",
    "energy_only_cs",
    "latency_only_cs",
    "fixed_weight_cs",
    "adaptive_weight_nocs",
    "adaptive_weight_flip",
    "adaptive_age",
    "fixed_age",
    "eps_greedy_cs",
}


# ============================================================
# 1. AVAILABILITY DAN VALIDASI
# ============================================================

def simulate_client_availability(
    client_id,
    round_number,
    seed=RANDOM_SEED,
    probability_unavailable=PROB_TIDAK_TERSEDIA_DEFAULT,
):
    """Menghasilkan status online/offline secara reproducible."""

    if not 0.0 <= probability_unavailable <= 1.0:
        raise ValueError(
            "probability_unavailable harus berada pada rentang 0–1."
        )

    rng = random.Random(
        f"{seed}_{round_number}_{client_id}"
    )

    return rng.random() >= probability_unavailable


def validate_inputs(clients, X_test, y_test):
    """Memvalidasi struktur klien dan dataset evaluasi."""

    if not clients:
        raise ValueError("Daftar klien tidak boleh kosong.")

    if X_test is None or y_test is None:
        raise ValueError("X_test dan y_test tidak boleh None.")

    X_test = np.asarray(X_test)
    y_test = np.asarray(y_test).reshape(-1)

    if X_test.ndim != 2:
        raise ValueError("X_test harus berupa matriks dua dimensi.")

    if len(X_test) == 0 or len(y_test) == 0:
        raise ValueError("Dataset pengujian tidak boleh kosong.")

    if len(X_test) != len(y_test):
        raise ValueError(
            "Jumlah sampel X_test dan y_test tidak sama."
        )

    if X_test.shape[1] != NUM_FEATURES:
        raise ValueError(
            f"Jumlah fitur harus {NUM_FEATURES}, "
            f"ditemukan {X_test.shape[1]}."
        )

    required_keys = {
        "client_id",
        "X",
        "y",
        "num_samples",
    }

    client_ids = []

    for client in clients:
        missing = required_keys - set(client.keys())

        if missing:
            raise ValueError(
                f"Data klien tidak lengkap: {sorted(missing)}."
            )

        try:
            client_id = int(client["client_id"])
            num_samples = int(client["num_samples"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "client_id dan num_samples harus berupa integer."
            ) from exc

        client_ids.append(client_id)

        X_local = np.asarray(client["X"])
        y_local = np.asarray(client["y"]).reshape(-1)

        if X_local.ndim != 2:
            raise ValueError(
                f"Fitur klien {client_id} harus dua dimensi."
            )

        if X_local.shape[1] != NUM_FEATURES:
            raise ValueError(
                f"Jumlah fitur klien {client_id} tidak sesuai."
            )

        if len(X_local) == 0 or len(y_local) == 0:
            raise ValueError(
                f"Klien {client_id} tidak memiliki sampel training."
            )

        if len(X_local) != len(y_local):
            raise ValueError(
                f"Jumlah X dan y tidak sama pada klien {client_id}."
            )

        if num_samples != len(y_local):
            raise ValueError(
                f"num_samples klien {client_id} tidak cocok "
                "dengan jumlah label lokal."
            )

        if not np.all(np.isfinite(X_local)):
            raise ValueError(
                f"Fitur klien {client_id} mengandung NaN atau infinity."
            )

        if not np.all(np.isfinite(y_local)):
            raise ValueError(
                f"Label klien {client_id} mengandung NaN atau infinity."
            )

    if len(client_ids) != len(set(client_ids)):
        raise ValueError("client_id harus unik.")

    if not np.all(np.isfinite(X_test)):
        raise ValueError("X_test mengandung NaN atau infinity.")

    if not np.all(np.isfinite(y_test)):
        raise ValueError("y_test mengandung NaN atau infinity.")


def copy_parameters(parameters):
    """Menyalin parameter model agar array tidak berbagi referensi."""

    return {
        key: np.array(value, copy=True)
        for key, value in parameters.items()
    }


# ============================================================
# 2. ESTIMASI ENERGI DAN LATENSI KOMUNIKASI
# ============================================================

def estimate_computational_energy(
    training_time_seconds,
    cpu_utilization,
    reference_power_watts=REFERENCE_CPU_POWER_WATTS,
):
    """
    Estimasi energi komputasi:
        E = P_ref * U_CPU * T_train

    P_ref dalam watt, U_CPU dalam rentang 0–1,
    T_train dalam detik, E dalam joule.
    """

    if (
        not np.isfinite(training_time_seconds)
        or training_time_seconds < 0
    ):
        raise ValueError(
            "Waktu training harus finite dan tidak negatif."
        )

    if (
        not np.isfinite(cpu_utilization)
        or not 0.0 <= cpu_utilization <= 1.0
    ):
        raise ValueError(
            "Utilisasi CPU harus finite dan berada pada rentang 0–1."
        )

    if (
        not np.isfinite(reference_power_watts)
        or reference_power_watts < 0
    ):
        raise ValueError(
            "Daya referensi harus finite dan tidak negatif."
        )

    return float(
        reference_power_watts
        * cpu_utilization
        * training_time_seconds
    )


def get_bandwidth_range_bps(network_condition):
    """
    Mengubah rentang latensi menjadi rentang bandwidth berdasarkan:
        L_sim = 2 * M_bits / B_bps
    """

    if network_condition not in NETWORK_PROFILES:
        raise ValueError(
            f"Kondisi jaringan tidak dikenal: {network_condition}. "
            f"Pilihan: {list(NETWORK_PROFILES.keys())}"
        )

    latency_range = NETWORK_PROFILES[
        network_condition
    ].get("latency_ms")

    if (
        not isinstance(latency_range, (tuple, list))
        or len(latency_range) != 2
    ):
        raise ValueError(
            f"Konfigurasi latency_ms tidak valid untuk "
            f"{network_condition}."
        )

    min_latency_ms, max_latency_ms = map(
        float,
        latency_range,
    )

    if (
        not np.isfinite(min_latency_ms)
        or not np.isfinite(max_latency_ms)
        or min_latency_ms <= 0
        or max_latency_ms < min_latency_ms
    ):
        raise ValueError(
            f"Rentang latensi tidak valid: {latency_range}"
        )

    model_size_bits = MODEL_SIZE_BYTES * 8

    min_bandwidth_bps = (
        2.0 * model_size_bits / (max_latency_ms / 1000.0)
    )

    max_bandwidth_bps = (
        2.0 * model_size_bits / (min_latency_ms / 1000.0)
    )

    return (
        float(min_bandwidth_bps),
        float(max_bandwidth_bps),
    )


def estimate_communication_latency(
    bandwidth_bps,
    model_size_bytes=MODEL_SIZE_BYTES,
):
    """
    Mengestimasi latency pertukaran model dalam milidetik:
        L_sim = 2 * M_bits / B_bps
    """

    if (
        not np.isfinite(bandwidth_bps)
        or bandwidth_bps <= 0
    ):
        raise ValueError(
            "Bandwidth harus finite dan lebih besar dari nol."
        )

    if (
        not np.isfinite(model_size_bytes)
        or model_size_bytes <= 0
    ):
        raise ValueError(
            "Ukuran model harus finite dan lebih besar dari nol."
        )

    model_size_bits = model_size_bytes * 8

    latency_seconds = (
        2.0 * model_size_bits / bandwidth_bps
    )

    return float(latency_seconds * 1000.0)


def simulate_client_conditions(
    network_condition="moderate",
    seed=RANDOM_SEED,
):
    """Menghasilkan kondisi jaringan dan CPU secara reproducible."""

    if network_condition not in NETWORK_PROFILES:
        raise ValueError(
            f"Kondisi jaringan tidak dikenal: {network_condition}."
        )

    rng = np.random.default_rng(seed)

    min_bandwidth, max_bandwidth = (
        get_bandwidth_range_bps(network_condition)
    )

    bandwidth_bps = float(
        rng.uniform(min_bandwidth, max_bandwidth)
    )

    cpu_min, cpu_max = CPU_UTILIZATION_RANGE

    if not (0.0 <= cpu_min <= cpu_max <= 1.0):
        raise ValueError(
            "CPU_UTILIZATION_RANGE harus berada pada rentang 0–1 "
            "dan nilai minimum tidak boleh melebihi maksimum."
        )

    cpu_utilization = float(
        rng.uniform(cpu_min, cpu_max)
    )

    latency_ms = estimate_communication_latency(
        bandwidth_bps=bandwidth_bps,
        model_size_bytes=MODEL_SIZE_BYTES,
    )

    return {
        "bandwidth_bps": bandwidth_bps,
        "cpu_utilization": cpu_utilization,
        "communication_latency_ms": latency_ms,
        "network_condition": network_condition,
    }


# ============================================================
# 2A. PROFIL PERANGKAT TETAP UNTUK MODE PERSISTENT
# ============================================================

def build_device_profiles(client_ids, seed, network_condition):
    """
    Membuat profil dasar perangkat yang tetap per klien.

    Profil yang sama digunakan lintas metode untuk seed dan
    himpunan kandidat yang sama.
    """

    if network_condition not in NETWORK_PROFILES:
        raise ValueError(
            f"Kondisi jaringan tidak dikenal: {network_condition}."
        )

    if SPEED_RANGE[0] <= 0 or SPEED_RANGE[1] < SPEED_RANGE[0]:
        raise ValueError("SPEED_RANGE tidak valid.")

    if (
        POWER_RANGE_WATTS[0] <= 0
        or POWER_RANGE_WATTS[1] < POWER_RANGE_WATTS[0]
    ):
        raise ValueError("POWER_RANGE_WATTS tidak valid.")

    rng = np.random.default_rng(seed + 777)

    lat_lo, lat_hi = NETWORK_PROFILES[
        network_condition
    ]["latency_ms"]

    if lat_lo <= 0 or lat_hi < lat_lo:
        raise ValueError(
            f"Rentang latensi tidak valid untuk {network_condition}."
        )

    def log_u(lo, hi):
        if lo <= 0 or hi < lo:
            raise ValueError(
                f"Batas distribusi log-uniform tidak valid: {lo}, {hi}"
            )
        return float(
            np.exp(rng.uniform(np.log(lo), np.log(hi)))
        )

    devs = {}

    for cid in sorted(client_ids):
        devs[cid] = {
            "speed": log_u(*SPEED_RANGE),
            "power_w": float(
                rng.uniform(*POWER_RANGE_WATTS)
            ),
            "base_latency_ms": log_u(lat_lo, lat_hi),
            "base_util": float(
                rng.uniform(*CPU_UTILIZATION_RANGE)
            ),
        }

    return devs


# ============================================================
# 2B. LINTASAN KONDISI PER KLIEN DAN RONDE
# ============================================================

def build_trajectories(devs, seed, num_rounds, dynamic=True):
    """
    Membuat lintasan kondisi per klien dan ronde.

    Noise AR(1) menghasilkan variasi berkorelasi antar-ronde.
    Regime bergantian antara guncangan latensi dan guncangan daya.

    Lintasan dibangkitkan sebelum simulasi, sehingga tidak
    bergantung pada metode pemilihan klien.
    """

    if not 0.0 <= NOISE_RHO < 1.0:
        raise ValueError("NOISE_RHO harus berada pada rentang [0, 1).")

    if NOISE_SIGMA < 0:
        raise ValueError("NOISE_SIGMA tidak boleh negatif.")

    if REGIME_PERIOD < 1:
        raise ValueError("REGIME_PERIOD harus minimal 1.")

    if not 0.0 <= REGIME_FRAC <= 1.0:
        raise ValueError("REGIME_FRAC harus berada pada rentang 0–1.")

    if LATENCY_SHOCK <= 0 or POWER_SHOCK <= 0:
        raise ValueError(
            "LATENCY_SHOCK dan POWER_SHOCK harus lebih besar dari nol."
        )

    traj = {}
    k = float(np.sqrt(1.0 - NOISE_RHO ** 2))

    for cid, d in devs.items():
        rng = np.random.default_rng(seed * 1000003 + cid)

        zl = 0.0
        zu = 0.0

        for r in range(1, num_rounds + 1):
            zl = (
                NOISE_RHO * zl
                + k * NOISE_SIGMA * rng.standard_normal()
            )

            zu = (
                NOISE_RHO * zu
                + k * NOISE_SIGMA * rng.standard_normal()
            )

            lat_mult = 1.0
            pow_mult = 1.0

            block = (r - 1) // REGIME_PERIOD

            if dynamic and block > 0:
                # Seed sequence deterministik untuk klien dan blok ini.
                rb = np.random.default_rng(
                    np.random.SeedSequence([seed, block, cid])
                )

                if block % 2 == 1:
                    # Regime ganjil: guncangan dominan latensi.
                    if rb.random() < REGIME_FRAC:
                        lat_mult = LATENCY_SHOCK
                else:
                    # Regime genap: guncangan dominan daya/energi.
                    if rb.random() < REGIME_FRAC:
                        pow_mult = POWER_SHOCK

            latency_ms = (
                d["base_latency_ms"]
                * np.exp(zl)
                * lat_mult
            )

            cpu_util = np.clip(
                d["base_util"] * np.exp(zu),
                0.05,
                1.0,
            )

            traj[(cid, r)] = {
                "speed": float(d["speed"]),
                "power_w": float(d["power_w"] * pow_mult),
                "latency_ms": float(latency_ms),
                "cpu_util": float(cpu_util),
            }

    return traj


# ============================================================
# 3. AGREGASI FEDAVG
# ============================================================

def aggregate_fedavg(local_updates):
    """
    FedAvg berbobot jumlah sampel:
        w_global = sum(n_i * w_i) / sum(n_i)
    """

    if not local_updates:
        raise ValueError(
            "Tidak ada pembaruan lokal untuk agregasi FedAvg."
        )

    total_samples = sum(
        int(update["num_samples"])
        for update in local_updates
    )

    if total_samples <= 0:
        raise ValueError(
            "Total sampel FedAvg harus lebih besar dari nol."
        )

    first_parameters = local_updates[0]["parameters"]
    expected_keys = set(first_parameters.keys())

    aggregated = {
        key: np.zeros_like(value, dtype=np.float64)
        for key, value in first_parameters.items()
    }

    for update in local_updates:
        parameters = update["parameters"]
        num_samples = int(update["num_samples"])

        if num_samples <= 0:
            raise ValueError(
                "Jumlah sampel setiap pembaruan harus positif."
            )

        if set(parameters.keys()) != expected_keys:
            raise ValueError(
                "Struktur parameter model lokal tidak konsisten."
            )

        weight = num_samples / total_samples

        for key in aggregated:
            parameter_value = np.asarray(parameters[key])

            if parameter_value.shape != aggregated[key].shape:
                raise ValueError(
                    f"Bentuk parameter {key} tidak konsisten."
                )

            if not np.all(np.isfinite(parameter_value)):
                raise ValueError(
                    f"Parameter {key} mengandung NaN atau infinity."
                )

            aggregated[key] += (
                weight * parameter_value.astype(np.float64)
            )

    return {
        key: value.astype(
            np.asarray(first_parameters[key]).dtype
        )
        for key, value in aggregated.items()
    }


# ============================================================
# 4. SIMULASI FEDERATED LEARNING
# ============================================================

def run_simulation(
    clients,
    X_test,
    y_test,
    method="adaptive_weight",
    num_clients=None,
    top_k=None,
    num_rounds=None,
    seed=RANDOM_SEED,
    network_condition="moderate",
    workload_level="medium",
    availability_schedule=None,
    probability_unavailable=PROB_TIDAK_TERSEDIA_DEFAULT,
    hetero_mode="iid",
    dynamic_regimes=True,
    probe_latency=False,
):
    """
    Menjalankan simulasi Federated Learning.

    hetero_mode:
        "iid"        : perilaku simulasi lama.
        "persistent" : profil perangkat tetap per klien.

    dynamic_regimes:
        Jika True, mode persistent menggunakan regime dinamis
        yang bergantian antara guncangan latensi dan daya.
    """

    # --------------------------------------------------------
    # A. VALIDASI PARAMETER
    # --------------------------------------------------------

    if method not in VALID_METHODS:
        raise ValueError(
            f"Metode '{method}' tidak dikenal. "
            f"Pilihan: {sorted(VALID_METHODS)}"
        )

    if hetero_mode not in ("iid", "persistent"):
        raise ValueError(
            "hetero_mode harus 'iid' atau 'persistent'."
        )

    if not isinstance(dynamic_regimes, bool):
        raise ValueError("dynamic_regimes harus bernilai boolean.")

    if num_clients is None:
        num_clients = DEFAULT_NUM_CLIENTS

    if top_k is None:
        top_k = DEFAULT_TOP_K

    if num_rounds is None:
        num_rounds = NUM_ROUNDS

    for name, value in (
        ("num_clients", num_clients),
        ("top_k", top_k),
        ("num_rounds", num_rounds),
    ):
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 1
        ):
            raise ValueError(
                f"{name} harus berupa integer positif."
            )

    if workload_level not in WORKLOAD_TIME_FACTORS:
        raise ValueError(
            f"Workload tidak dikenal: {workload_level}. "
            f"Pilihan: {list(WORKLOAD_TIME_FACTORS.keys())}"
        )

    if network_condition not in NETWORK_PROFILES:
        raise ValueError(
            f"Kondisi jaringan tidak dikenal: {network_condition}. "
            f"Pilihan: {list(NETWORK_PROFILES.keys())}"
        )

    if (
        not np.isfinite(probability_unavailable)
        or not 0.0 <= probability_unavailable <= 1.0
    ):
        raise ValueError(
            "probability_unavailable harus berada pada rentang 0–1."
        )

    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.int64).reshape(-1)

    validate_inputs(clients, X_test, y_test)

    # --------------------------------------------------------
    # B. MENENTUKAN KANDIDAT KLIEN
    # --------------------------------------------------------

    candidate_clients = select_candidate_clients(
        clients,
        num_clients,
    )

    if not candidate_clients:
        raise ValueError("Tidak ada kandidat klien.")

    if len(candidate_clients) != num_clients:
        raise ValueError(
            f"Diminta {num_clients} kandidat, tetapi hanya "
            f"{len(candidate_clients)} yang tersedia."
        )

    candidate_ids = [
        int(client["client_id"])
        for client in candidate_clients
    ]

    client_map = {
        int(client["client_id"]): client
        for client in candidate_clients
    }

    # Entropy hanya digunakan oleh metode utility.
    normalized_entropy = None

    if method == "adaptive_weight_utility":
        entropy_path = (
            Path(__file__).resolve().parent
            / "data_utility_analysis.csv"
        )

        if not entropy_path.is_file():
            raise FileNotFoundError(
                f"File entropy tidak ditemukan: {entropy_path}"
            )

        entropy_by_subject = {}

        with entropy_path.open(
            mode="r",
            encoding="utf-8-sig",
            newline="",
        ) as csv_file:
            reader = csv.DictReader(csv_file)

            required_columns = {
                "subject_id",
                "normalized_entropy",
            }

            if (
                not reader.fieldnames
                or not required_columns.issubset(reader.fieldnames)
            ):
                raise ValueError(
                    "CSV entropy harus memiliki kolom "
                    "'subject_id' dan 'normalized_entropy'."
                )

            for row in reader:
                subject_id = int(row["subject_id"])
                entropy_value = float(row["normalized_entropy"])

                if subject_id in entropy_by_subject:
                    raise ValueError(
                        f"Subject ID duplikat pada CSV: {subject_id}"
                    )

                if (
                    not np.isfinite(entropy_value)
                    or not 0.0 <= entropy_value <= 1.0
                ):
                    raise ValueError(
                        f"Normalized entropy tidak valid "
                        f"untuk subject {subject_id}: {entropy_value}"
                    )

                entropy_by_subject[subject_id] = entropy_value

        normalized_entropy = {}

        for client_id, client in client_map.items():
            subject_id = int(client["subject_id"])

            if subject_id not in entropy_by_subject:
                raise ValueError(
                    f"Entropy untuk subject {subject_id} "
                    "tidak ditemukan di CSV."
                )

            normalized_entropy[client_id] = (
                entropy_by_subject[subject_id]
            )

        print(
            "[adaptive_weight_utility] Pemetaan entropy:",
            normalized_entropy,
        )

    # --------------------------------------------------------
    # C. INISIALISASI MODEL DAN PROFIL
    # --------------------------------------------------------

    global_model = SoftmaxLinear(seed=seed)

    global_parameters = copy_parameters(
        global_model.get_parameters()
    )

    # Profil seleksi diperbarui hanya setelah klien berpartisipasi.
    client_profiles = {}

    # Lintasan kondisi dibuat sebelum ronde dimulai.
    # Dengan demikian, kondisi tidak bergantung pada metode seleksi.
    trajectories = None

    if hetero_mode == "persistent":
        _devs = build_device_profiles(
            candidate_ids,
            seed,
            network_condition,
        )

        trajectories = build_trajectories(
            _devs,
            seed,
            num_rounds,
            dynamic_regimes,
        )

    round_results = []
    selection_history = []
    last_selected_round = {}

    workload_factor = float(
        WORKLOAD_TIME_FACTORS[workload_level]
    )

    # --------------------------------------------------------
    # D. SIKLUS RONDE
    # --------------------------------------------------------

    for round_number in range(1, num_rounds + 1):
        round_wall_start = time.perf_counter()

        # D1. Availability filtering
        if availability_schedule is None:
            availability = {
                client_id: simulate_client_availability(
                    client_id=client_id,
                    round_number=round_number,
                    seed=seed,
                    probability_unavailable=probability_unavailable,
                )
                for client_id in candidate_ids
            }
        else:
            scheduled_status = availability_schedule.get(
                round_number,
                {},
            )

            availability = {
                client_id: bool(
                    scheduled_status.get(client_id, True)
                )
                for client_id in candidate_ids
            }

        available_ids = [
            client_id
            for client_id in candidate_ids
            if availability[client_id]
        ]

        unavailable_ids = [
            client_id
            for client_id in candidate_ids
            if not availability[client_id]
        ]

        availability_status = {
            str(client_id): bool(availability[client_id])
            for client_id in candidate_ids
        }

        print(
            f"[{method}] Ronde {round_number:02d}/{num_rounds:02d} | "
            f"Online: {len(available_ids)}/{len(candidate_ids)} | "
            f"Offline: {unavailable_ids}"
        )

        # D2. Jika semua klien offline, lewati ronde.
        if not available_ids:
            round_wall_clock = (
                time.perf_counter() - round_wall_start
            )

            skipped_row = {
                "round": int(round_number),
                "method": method,
                "network_condition": network_condition,
                "workload_level": workload_level,
                "hetero_mode": hetero_mode,
                "dynamic_regimes": dynamic_regimes,
                "num_candidates": int(len(candidate_ids)),
                "num_available": 0,
                "num_unavailable": int(len(unavailable_ids)),
                "top_k": int(top_k),
                "num_selected": 0,
                "selected_clients": [],
                "available_clients": [],
                "unavailable_clients": unavailable_ids,
                "availability_status": availability_status,
                "round_completed": False,
                "round_skipped": True,
                "estimated_energy_joules": None,
                "mean_estimated_energy_joules": None,
                "communication_latency_ms": None,
                "local_training_time_seconds": None,
                "round_completion_time_seconds": None,
                "round_wall_clock_time_seconds": float(
                    round_wall_clock
                ),
                "global_loss": None,
                "global_accuracy": None,
                "energy_weight": None,
                "latency_weight": None,
                "selection_status": (
                    "round_skipped_no_available_clients"
                ),
                "participant_metrics": [],
            }

            round_results.append(skipped_row)

            selection_history.append({
                "round": int(round_number),
                "availability_status": availability_status,
                "available_clients": [],
                "unavailable_clients": unavailable_ids,
                "selected_clients": [],
                "ranking": [],
                "scores": {},
                "weights": {},
                "status": (
                    "round_skipped_no_available_clients"
                ),
                "cf_fixed_selected": None,
            })

            print(
                f"[{method}] Ronde {round_number:02d} dilewati: "
                "tidak ada klien online."
            )
            continue

        # Patch B: perbarui latensi yang diketahui selector
        # untuk klien tersedia yang sudah memiliki profil lengkap.
        # Biaya aktual ronde tetap memakai trajectories.
        if probe_latency and trajectories is not None:
            for client_id in available_ids:
                profile = client_profiles.get(client_id)

                if (
                    profile is not None
                    and "estimated_energy_joules" in profile
                    and (client_id, round_number) in trajectories
                ):
                    profile["communication_latency_ms"] = float(
                        trajectories[(client_id, round_number)]["latency_ms"]
                    )
        
        # Umur profil = jumlah ronde sejak klien terakhir berpartisipasi.
        ages = {
            cid: round_number - last_selected_round[cid]
            for cid in candidate_ids
            if cid in last_selected_round
        }

        # D3. Seleksi klien.
        selection_result = select_clients(
            client_ids=candidate_ids,
            profiles=client_profiles,
            top_k=top_k,
            method=method,
            seed=seed + round_number,
            round_number=round_number,
            availability=availability,
            normalized_entropy=normalized_entropy,
            ages=ages,
        )

        # Catat warm-up sebagai status khusus.
        if round_number == 1:
            selection_result["status"] = "common_warmup"

        # S7. Diagnostik kontrafaktual fixed_weight_cs.
        # Menggunakan profil dan availability yang sama.
        if (
            method in (
                "adaptive_weight",
                "adaptive_weight_disp",
                "adaptive_weight_flip",
            )
            and round_number > 1
        ):
            _cf = select_clients(
                client_ids=candidate_ids,
                profiles=client_profiles,
                top_k=top_k,
                method="fixed_weight_cs",
                seed=seed + round_number,
                round_number=round_number,
                availability=availability,
            )

            selection_result["cf_fixed_selected"] = [
                int(c)
                for c in _cf["selected_clients"]
            ]

            selection_result["cf_fixed_ranking"] = [
                int(c) for c in _cf.get("ranking", [])
            ]
            selection_result["cf_fixed_scores"] = _cf.get("scores", {})
            selection_result["cf_fixed_weights"] = _cf.get("weights", {})
        
        selected_ids = [
            int(client_id)
            for client_id in selection_result["selected_clients"]
        ]

        # Jika seleksi kosong, lewati ronde tanpa mengubah model
        # atau profil klien. Ronde berikutnya tetap dijalankan.
        if not selected_ids:
            round_wall_clock = (
                time.perf_counter() - round_wall_start
            )

            selection_status = selection_result.get(
                "profile_status",
                "empty_selection",
            )

            weights = selection_result.get("weights", {})

            skipped_row = {
                "round": int(round_number),
                "method": method,
                "network_condition": network_condition,
                "workload_level": workload_level,
                "hetero_mode": hetero_mode,
                "dynamic_regimes": dynamic_regimes,
                "num_candidates": int(len(candidate_ids)),
                "num_available": int(len(available_ids)),
                "num_unavailable": int(len(unavailable_ids)),
                "top_k": int(top_k),
                "num_selected": 0,
                "selected_clients": [],
                "available_clients": available_ids,
                "unavailable_clients": unavailable_ids,
                "availability_status": availability_status,
                "round_completed": False,
                "round_skipped": True,
                "estimated_energy_joules": None,
                "mean_estimated_energy_joules": None,
                "communication_latency_ms": None,
                "local_training_time_seconds": None,
                "round_completion_time_seconds": None,
                "round_wall_clock_time_seconds": float(
                    round_wall_clock
                ),
                "global_loss": None,
                "global_accuracy": None,
                "energy_weight": weights.get("energy"),
                "latency_weight": weights.get("latency"),
                "selection_status": (
                    f"round_skipped_{selection_status}"
                ),
                "participant_metrics": [],
            }

            round_results.append(skipped_row)

            selection_history.append({
                "round": int(round_number),
                "availability_status": availability_status,
                "available_clients": available_ids,
                "unavailable_clients": unavailable_ids,
                "selected_clients": [],
                "ranking": selection_result.get("ranking", []),
                "scores": selection_result.get("scores", {}),
                "weights": weights,
                "status": f"round_skipped_{selection_status}",
                "cf_fixed_ranking": selection_result.get(
                    "cf_fixed_ranking", []
                ),
                "cf_fixed_scores": selection_result.get(
                    "cf_fixed_scores", {}
                ),
                "cf_fixed_weights": selection_result.get(
                    "cf_fixed_weights", {}
                ),
            })

            print(
                f"[{method}] Ronde {round_number:02d} dilewati: "
                "tidak ada klien yang terpilih."
            )
            continue

        invalid_ids = set(selected_ids) - set(candidate_ids)

        if invalid_ids:
            raise RuntimeError(
                "Seleksi menghasilkan ID klien yang tidak dikenal: "
                f"{sorted(invalid_ids)}"
            )

        unavailable_selected = (
            set(selected_ids) & set(unavailable_ids)
        )

        if unavailable_selected:
            raise RuntimeError(
                "Algoritma memilih klien offline: "
                f"{sorted(unavailable_selected)}"
            )

        # Warm-up dan no_selection harus memilih seluruh klien online.
        if round_number == 1 or method == "no_selection":
            if set(selected_ids) != set(available_ids):
                raise RuntimeError(
                    "Warm-up/no_selection harus memilih semua "
                    "klien yang tersedia."
                )
        elif len(selected_ids) > top_k:
            raise RuntimeError(
                f"Jumlah klien terpilih ({len(selected_ids)}) "
                f"melebihi top_k ({top_k})."
            )

        # D4. Pelatihan lokal.
        local_updates = []
        participant_metrics = []

        for client_id in selected_ids:
            client = client_map[client_id]

            X_local = np.asarray(
                client["X"],
                dtype=np.float32,
            )

            y_local = np.asarray(
                client["y"],
                dtype=np.int64,
            ).reshape(-1)

            local_seed = (
                seed
                + round_number * 1000
                + client_id
            )

            local_model = SoftmaxLinear(seed=local_seed)

            local_model.set_parameters(
                copy_parameters(global_parameters)
            )

            # Pelatihan aktual tetap dijalankan untuk memperbarui model.
            # Pada mode persistent, waktu aktual hanya diagnostik.
            training_start = time.perf_counter()

            training_info = local_model.train_local(
                X_local,
                y_local,
                epochs=LOCAL_EPOCHS,
                batch_size=LOCAL_BATCH_SIZE,
                learning_rate=LEARNING_RATE,
                seed=local_seed,
            )

            measured_training_time = (
                time.perf_counter() - training_start
            )

            effective_training_time = (
                measured_training_time * workload_factor
            )

            # S6. Mode IID mempertahankan model kondisi lama.
            if trajectories is None:
                conditions = simulate_client_conditions(
                    network_condition=network_condition,
                    seed=(
                        seed
                        + round_number * 10000
                        + client_id
                    ),
                )

                energy_joules = estimate_computational_energy(
                    training_time_seconds=effective_training_time,
                    cpu_utilization=conditions["cpu_utilization"],
                )

                latency_ms = conditions[
                    "communication_latency_ms"
                ]

            # S6. Mode persistent menggunakan profil dan lintasan.
            else:
                tc = trajectories[(client_id, round_number)]

                effective_training_time = (
                    SEC_PER_SAMPLE_EPOCH
                    * len(y_local)
                    * LOCAL_EPOCHS
                    / tc["speed"]
                ) * workload_factor

                latency_ms = tc["latency_ms"]

                conditions = {
                    "cpu_utilization": tc["cpu_util"],
                    "communication_latency_ms": latency_ms,
                    "bandwidth_bps": (
                        2.0
                        * MODEL_SIZE_BYTES
                        * 8.0
                        / (latency_ms / 1000.0)
                    ),
                }

                energy_joules = estimate_computational_energy(
                    training_time_seconds=effective_training_time,
                    cpu_utilization=tc["cpu_util"],
                    reference_power_watts=tc["power_w"],
                )

            local_parameters = copy_parameters(
                local_model.get_parameters()
            )

            local_updates.append({
                "client_id": int(client_id),
                "parameters": local_parameters,
                "num_samples": int(len(y_local)),
            })

            # Profil untuk seleksi diperbarui hanya bagi peserta.
            client_profiles[client_id] = {
                "estimated_energy_joules": float(
                    energy_joules
                ),
                "communication_latency_ms": float(
                    latency_ms
                ),
            }
            last_selected_round[client_id] = int(round_number)
            
            participant_metrics.append({
                "client_id": int(client_id),
                "num_samples": int(len(y_local)),
                "estimated_energy_joules": float(
                    energy_joules
                ),
                "communication_latency_ms": float(
                    latency_ms
                ),
                "local_training_time_seconds": float(
                    effective_training_time
                ),
                "measured_training_time_seconds": float(
                    measured_training_time
                ),
                "cpu_utilization": float(
                    conditions["cpu_utilization"]
                ),
                "bandwidth_bps": float(
                    conditions["bandwidth_bps"]
                ),
                "mean_epoch_loss": float(
                    training_info["mean_epoch_loss"]
                ),
                "final_epoch_loss": float(
                    training_info["final_epoch_loss"]
                ),
            })

        # D5. Agregasi FedAvg.
        global_parameters = aggregate_fedavg(local_updates)

        global_model.set_parameters(
            copy_parameters(global_parameters)
        )

        # D6. Evaluasi model global.
        evaluation = global_model.evaluate(X_test, y_test)

        # D7. Ringkasan metrik ronde.
        energies = [
            item["estimated_energy_joules"]
            for item in participant_metrics
        ]

        latencies = [
            item["communication_latency_ms"]
            for item in participant_metrics
        ]

        training_times = [
            item["local_training_time_seconds"]
            for item in participant_metrics
        ]

        # Completion time dengan asumsi training lokal paralel.
        participant_round_times = [
            item["local_training_time_seconds"]
            + item["communication_latency_ms"] / 1000.0
            for item in participant_metrics
        ]

        estimated_round_completion_time = max(
            participant_round_times
        )

        weight_info = selection_result.get("weights", {})

        round_wall_clock = (
            time.perf_counter() - round_wall_start
        )

        row = {
            "round": int(round_number),
            "method": method,
            "network_condition": network_condition,
            "workload_level": workload_level,
            "hetero_mode": hetero_mode,
            "dynamic_regimes": dynamic_regimes,
            "num_candidates": int(len(candidate_ids)),
            "num_available": int(len(available_ids)),
            "num_unavailable": int(len(unavailable_ids)),
            "top_k": int(top_k),
            "num_selected": int(len(selected_ids)),
            "selected_clients": selected_ids,
            "available_clients": available_ids,
            "unavailable_clients": unavailable_ids,
            "availability_status": availability_status,
            "round_completed": True,
            "round_skipped": False,
            "estimated_energy_joules": float(sum(energies)),
            "mean_estimated_energy_joules": float(
                np.mean(energies)
            ),
            "communication_latency_ms": float(
                np.mean(latencies)
            ),
            "local_training_time_seconds": float(
                np.mean(training_times)
            ),
            "round_completion_time_seconds": float(
                estimated_round_completion_time
            ),
            "round_wall_clock_time_seconds": float(
                round_wall_clock
            ),
            "global_loss": float(evaluation["loss"]),
            "global_accuracy": float(evaluation["accuracy"]),
            "energy_weight": weight_info.get("energy"),
            "latency_weight": weight_info.get("latency"),
            "selection_status": selection_result.get(
                "status",
                selection_result.get("profile_status", "unknown"),
            ),
            "participant_metrics": participant_metrics,
        }

        round_results.append(row)

        # S8. Simpan riwayat seleksi beserta pilihan kontrafaktual.
        selection_history.append({
            "round": int(round_number),
            "availability_status": availability_status,
            "available_clients": available_ids,
            "unavailable_clients": unavailable_ids,
            "selected_clients": selected_ids,
            "ranking": selection_result.get("ranking", []),
            "scores": selection_result.get("scores", {}),
            "weights": weight_info,
            "status": selection_result.get(
                "status",
                selection_result.get("profile_status", "unknown"),
            ),

            "cf_fixed_selected": selection_result.get(
                "cf_fixed_selected"
            ),
            "cf_fixed_ranking": selection_result.get(
                "cf_fixed_ranking", []
            ),
            "cf_fixed_scores": selection_result.get(
                "cf_fixed_scores", {}
            ),
            "cf_fixed_weights": selection_result.get(
                "cf_fixed_weights", {}
            ),

        })

        print(
            f"[{method}] Ronde {round_number:02d}/{num_rounds:02d} | "
            f"Terpilih: {selected_ids} | "
            f"Energi: {sum(energies):.6f} J | "
            f"Latensi rata-rata: {np.mean(latencies):.3f} ms | "
            f"Akurasi global: {evaluation['accuracy']:.4f}"
        )

    # ========================================================
    # 5. RINGKASAN HASIL SIMULASI
    # ========================================================

    completed_rounds = [
        row
        for row in round_results
        if row["round_completed"]
    ]

    skipped_rounds = [
        row
        for row in round_results
        if row["round_skipped"]
    ]

    # Evaluasi akhir dilakukan terpisah dari rata-rata ronde.
    final_evaluation = global_model.evaluate(X_test, y_test)

    if completed_rounds:
        global_accuracy_mean = float(
            np.mean([
                row["global_accuracy"]
                for row in completed_rounds
            ])
        )

        global_loss_mean = float(
            np.mean([
                row["global_loss"]
                for row in completed_rounds
            ])
        )
    else:
        global_accuracy_mean = None
        global_loss_mean = None

    return {
        "method": method,
        "num_candidates": int(len(candidate_ids)),
        "top_k": int(top_k),
        "num_rounds": int(num_rounds),
        "num_rounds_completed": int(len(completed_rounds)),
        "num_rounds_skipped": int(len(skipped_rounds)),
        "training_performed": bool(completed_rounds),
        "seed": int(seed),
        "network_condition": network_condition,
        "workload_level": workload_level,
        "hetero_mode": hetero_mode,
        "dynamic_regimes": dynamic_regimes,
        "probability_unavailable": float(
            probability_unavailable
        ),
        "global_accuracy_mean": global_accuracy_mean,
        "global_loss_mean": global_loss_mean,
        "final_evaluation": {
            "loss": float(final_evaluation["loss"]),
            "accuracy": float(final_evaluation["accuracy"]),
        },
        "round_results": round_results,
        "selection_history": selection_history,
        "client_profiles": copy.deepcopy(client_profiles),
        "final_parameters": copy_parameters(
            global_model.get_parameters()
        ),
    }


# ============================================================
# 6. UJI MANDIRI DENGAN DATA SINTETIS
# ============================================================

def self_test():
    """
    Uji integrasi dengan data sintetis.
    Ini bukan hasil eksperimen penelitian UCI HAR.
    """

    print("=" * 65)
    print("UJI MANDIRI simulation.py")
    print("=" * 65)

    rng = np.random.default_rng(RANDOM_SEED)

    synthetic_clients = []

    for client_id in range(1, 4):
        num_samples = 48

        X_local = rng.normal(
            size=(num_samples, NUM_FEATURES)
        ).astype(np.float32)

        y_local = rng.integers(
            low=0,
            high=NUM_CLASSES,
            size=num_samples,
        ).astype(np.int64)

        synthetic_clients.append({
            "client_id": client_id,
            "subject_id": client_id,
            "X": X_local,
            "y": y_local,
            "subjects": [client_id],
            "num_samples": num_samples,
        })

    X_test = rng.normal(
        size=(60, NUM_FEATURES)
    ).astype(np.float32)

    y_test = rng.integers(
        low=0,
        high=NUM_CLASSES,
        size=60,
    ).astype(np.int64)

    test_availability_schedule = {
        1: {
            1: True,
            2: True,
            3: True,
        },
        2: {
            1: False,
            2: False,
            3: True,
        },
    }

    # --------------------------------------------------------
    # Uji default IID untuk memastikan kompatibilitas lama.
    # --------------------------------------------------------

    result = run_simulation(
        clients=synthetic_clients,
        X_test=X_test,
        y_test=y_test,
        method="adaptive_weight",
        num_clients=3,
        top_k=2,
        num_rounds=2,
        seed=RANDOM_SEED,
        network_condition="moderate",
        workload_level="medium",
        availability_schedule=test_availability_schedule,
        probability_unavailable=PROB_TIDAK_TERSEDIA_DEFAULT,
        hetero_mode="iid",
    )

    assert result["num_rounds_completed"] == 2
    assert result["num_rounds_skipped"] == 0

    first_round = result["round_results"][0]
    second_round = result["round_results"][1]

    assert set(first_round["selected_clients"]) == {1, 2, 3}
    assert second_round["selected_clients"] == [3]

    assert first_round["round_completed"] is True
    assert first_round["round_skipped"] is False
    assert second_round["round_completed"] is True
    assert second_round["round_skipped"] is False

    assert (
        second_round["round_completion_time_seconds"] is not None
    )

    assert second_round["round_wall_clock_time_seconds"] >= 0

    assert np.isfinite(result["global_accuracy_mean"])
    assert np.isfinite(result["global_loss_mean"])
    assert np.isfinite(result["final_evaluation"]["accuracy"])
    assert np.isfinite(result["final_evaluation"]["loss"])

    # --------------------------------------------------------
    # Uji mode persistent dengan regime dinamis.
    # --------------------------------------------------------

    persistent_result = run_simulation(
        clients=synthetic_clients,
        X_test=X_test,
        y_test=y_test,
        method="adaptive_weight",
        num_clients=3,
        top_k=2,
        num_rounds=2,
        seed=RANDOM_SEED,
        network_condition="mixed",
        workload_level="medium",
        availability_schedule=test_availability_schedule,
        probability_unavailable=PROB_TIDAK_TERSEDIA_DEFAULT,
        hetero_mode="iid",
        dynamic_regimes=True,
        probe_latency=False,
    )

    assert persistent_result["num_rounds_completed"] == 2
    assert persistent_result["num_rounds_skipped"] == 0
    assert persistent_result["hetero_mode"] == "persistent"
    assert persistent_result["dynamic_regimes"] is True

    for round_row in persistent_result["round_results"]:
        if round_row["round_completed"]:
            for metric in round_row["participant_metrics"]:
                assert metric["local_training_time_seconds"] > 0
                assert metric["estimated_energy_joules"] >= 0
                assert metric["communication_latency_ms"] > 0
                assert metric["bandwidth_bps"] > 0

    # --------------------------------------------------------
    # Uji semua klien offline pada seluruh ronde.
    # --------------------------------------------------------

    all_offline_schedule = {
        1: {1: False, 2: False, 3: False},
        2: {1: False, 2: False, 3: False},
    }

    offline_result = run_simulation(
        clients=synthetic_clients,
        X_test=X_test,
        y_test=y_test,
        method="adaptive_weight",
        num_clients=3,
        top_k=2,
        num_rounds=2,
        seed=RANDOM_SEED,
        network_condition="moderate",
        workload_level="medium",
        availability_schedule=all_offline_schedule,
    )

    assert offline_result["num_rounds_completed"] == 0
    assert offline_result["num_rounds_skipped"] == 2
    assert offline_result["training_performed"] is False
    assert offline_result["global_accuracy_mean"] is None
    assert offline_result["global_loss_mean"] is None
    assert len(offline_result["client_profiles"]) == 0

    print("\n" + "=" * 65)
    print("RINGKASAN UJI")
    print("=" * 65)

    print("Uji normal IID:")
    print("  Ronde diminta:", result["num_rounds"])
    print("  Ronde selesai:", result["num_rounds_completed"])
    print("  Ronde dilewati:", result["num_rounds_skipped"])
    print("  Akurasi global rata-rata:", result["global_accuracy_mean"])
    print("  Loss global rata-rata:", result["global_loss_mean"])
    print("  Evaluasi akhir:", result["final_evaluation"])

    print("\nUji persistent:")
    print("  Ronde selesai:", persistent_result["num_rounds_completed"])
    print("  Ronde dilewati:", persistent_result["num_rounds_skipped"])
    print("  Mode heterogenitas:", persistent_result["hetero_mode"])
    print("  Regime dinamis:", persistent_result["dynamic_regimes"])

    print("\nUji semua klien offline:")
    print("  Ronde selesai:", offline_result["num_rounds_completed"])
    print("  Ronde dilewati:", offline_result["num_rounds_skipped"])
    print("  Pelatihan dilakukan:", offline_result["training_performed"])

    print("\nUji mandiri simulation.py berhasil.")


if __name__ == "__main__":
    self_test()
