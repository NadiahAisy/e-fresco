
"""
config.py
Konfigurasi simulasi Federated Learning untuk Edge-IoT.

Nilai eksperimen di bawah adalah nilai awal yang dapat diubah.
Pastikan nilai final disesuaikan dengan rancangan metodologi penelitian.
"""

from pathlib import Path


# ============================================================
# 1. LOKASI PROYEK
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "hasil_eksperimen"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. REPRODUKSIBILITAS
# ============================================================

RANDOM_SEED = 42

# Probabilitas client tidak tersedia pada setiap ronde
PROB_TIDAK_TERSEDIA_DEFAULT = 0.15


# ============================================================
# 3. DATASET UCI HAR
# ============================================================

DATASET_NAME = "UCI HAR"

# UCI HAR memiliki 561 fitur dan 6 kelas aktivitas.
NUM_FEATURES = 561
NUM_CLASSES = 6

# Jumlah sampel pada pembagian resmi UCI HAR.
TRAIN_SAMPLES = 7352
TEST_SAMPLES = 2947

# Pembagian resmi berdasarkan subjek:
TRAIN_SUBJECTS = 21
TEST_SUBJECTS = 9

# Gunakan pembagian subjek resmi agar data test tidak bocor
# ke proses pelatihan.
USE_OFFICIAL_SUBJECT_SPLIT = True


# ============================================================
# 4. MODEL GLOBAL
# ============================================================

MODEL_TYPE = "softmax_linear"

# Model linear tanpa hidden layer:
# 561 input -> 6 output.
# Parameter = (561 * 6) + 6 bias = 3372.
NUM_MODEL_PARAMETERS = (
    NUM_FEATURES * NUM_CLASSES + NUM_CLASSES
)

# Float32 = 4 byte per parameter.
BYTES_PER_PARAMETER = 4

MODEL_SIZE_BYTES = NUM_MODEL_PARAMETERS * BYTES_PER_PARAMETER
MODEL_SIZE_KIB = MODEL_SIZE_BYTES / 1024

# Pengaturan pelatihan awal; sesuaikan dengan metodologi final.
LOCAL_EPOCHS = 10
LOCAL_BATCH_SIZE = 32
LEARNING_RATE = 0.01


# ============================================================
# 5. FEDERATED LEARNING
# ============================================================

# Nilai awal untuk eksperimen; dapat ditingkatkan setelah
# pengujian awal berjalan dengan benar.
NUM_ROUNDS = 10
NUM_REPEATS = 10

# Jumlah klien yang dipilih pada skenario default.
DEFAULT_NUM_CLIENTS = 3
DEFAULT_TOP_K = 2

# Satu klien dapat mewakili satu atau beberapa subjek.
# Pembagian data klien akan ditangani di dataset.py.
CLIENT_DATA_PARTITION = "by_subject"

# Agregasi FedAvg menggunakan jumlah sampel lokal klien
# yang berpartisipasi sebagai bobot agregasi.
AGGREGATION_METHOD = "fedavg"


# ============================================================
# 6. PEMILIHAN KLIEN ADAPTIF
# ============================================================

# Kedua metrik adalah biaya:
# nilai energi lebih rendah -> lebih baik
# nilai latensi lebih rendah -> lebih baik
ENERGY_METRIC = "estimated_energy_joules"
LATENCY_METRIC = "communication_latency_ms"

# Bobot awal dan batas bobot adaptif.
# Rumus ini merupakan konfigurasi awal, bukan klaim bahwa
# rumus tersebut sudah identik dengan persamaan pada proposal.
INITIAL_ENERGY_WEIGHT = 0.5
MIN_ENERGY_WEIGHT = 0.0
MAX_ENERGY_WEIGHT = 1.0

# Jika rumus adaptif pada Bab Metodologi berbeda, sesuaikan
# parameter dan implementasinya di client_selection.py.
ADAPTIVE_WEIGHT_RATE = 0.5

# Jika semua nilai sebuah metrik sama, normalisasi Min-Max
# pada client_selection.py harus memberi nilai sama untuk
# seluruh klien pada metrik tersebut.


# ============================================================
# 7. METODE PEMBANDING S1
# ============================================================

BASELINE_METHODS = [
    "no_selection",
    "random_selection",
    "energy_only",
    "latency_only",
    "fixed_weight",
    "adaptive_weight",
]

# Bobot untuk metode weighted scoring dengan bobot tetap.
FIXED_ENERGY_WEIGHT = 0.5
FIXED_LATENCY_WEIGHT = 0.5


# ============================================================
# 8. SKENARIO EKSPERIMEN S1-S5
# ============================================================

SCENARIOS = {
    # S1: perbandingan enam metode dengan konfigurasi sama.
    "S1": {
        "description": "Perbandingan metode pemilihan klien",
        "num_clients": 3,
        "top_k": 2,
        "methods": BASELINE_METHODS,
        "vary": None,
    },

    # S2: perubahan kondisi jaringan.
    "S2": {
        "description": "Variasi kondisi jaringan",
        "num_clients": 3,
        "top_k": 2,
        "methods": ["adaptive_weight"],
        "vary": "network_condition",
        "network_conditions": [
            "good",
            "moderate",
            "poor",
        ],
    },

    # S3: perubahan beban komputasi lokal.
    "S3": {
        "description": "Variasi beban pelatihan lokal",
        "num_clients": 3,
        "top_k": 2,
        "methods": ["adaptive_weight"],
        "vary": "local_training_workload",
        "workload_levels": [
            "low",
            "medium",
            "high",
        ],
    },

    # S4: variasi jumlah kandidat klien, Top-K tetap 2.
    "S4": {
        "description": "Variasi jumlah kandidat klien",
        "num_clients_values": [3, 6, 10, 15, 20],
        "top_k": 2,
        "methods": ["adaptive_weight"],
        "vary": "num_clients",
    },

    # S5: variasi jumlah klien terpilih, N = 3.
    "S5": {
        "description": "Variasi jumlah klien terpilih",
        "num_clients": 3,
        "top_k_values": [1, 2, 3],
        "methods": ["adaptive_weight"],
        "vary": "top_k",
    },
}


# ============================================================
# 9. PARAMETER SIMULASI JARINGAN
# ============================================================

# Angka berikut adalah parameter simulasi awal, bukan hasil
# pengukuran perangkat nyata.
NETWORK_PROFILES = {
    "good": {
        "latency_ms": (10.0, 30.0),
    },
    "moderate": {
        "latency_ms": (40.0, 100.0),
    },
    "poor": {
        "latency_ms": (120.0, 250.0),
    },
    "mixed": {
        "latency_ms": (10.0, 250.0),
    },
}


# ============================================================
# 10. PARAMETER SIMULASI KOMPUTASI
# ============================================================

# Estimasi energi komputasi:
# E = daya referensi (W) * utilisasi CPU * waktu pelatihan (s)
#
# Energi komunikasi tidak termasuk dalam rumus ini.
# Nilai daya referensi perlu dikalibrasi dengan perangkat.
REFERENCE_CPU_POWER_WATTS = 3.0

# Faktor variasi waktu pelatihan simulasi berdasarkan beban.
WORKLOAD_TIME_FACTORS = {
    "low": 0.75,
    "medium": 1.0,
    "high": 1.5,
}

# Rentang utilisasi CPU sintetis untuk simulasi awal.
CPU_UTILIZATION_RANGE = (0.40, 0.90)


# ============================================================
# 11. METRIK EVALUASI
# ============================================================

EVALUATION_METRICS = [
    "estimated_energy_joules",
    "communication_latency_ms",
    "local_training_time_seconds",
    "round_completion_time_seconds",
    "global_accuracy",
]


# ============================================================
# 12. FORMAT HASIL
# ============================================================

SAVE_RAW_JSON = True
SAVE_SUMMARY_CSV = True
SAVE_PLOTS_PNG = True

# Simpan konfigurasi dan seed bersama hasil eksperimen
# agar setiap hasil bisa ditelusuri kembali.
SAVE_EXPERIMENT_METADATA = True

# ============================================================
# 13. HETEROGENITAS KLIEN PERSISTEN DAN KONDISI DINAMIS
# ============================================================
SPEED_RANGE = (0.5, 2.0)           # faktor kecepatan CPU (log-uniform)
POWER_RANGE_WATTS = (1.5, 6.0)     # daya referensi per perangkat (W)
SEC_PER_SAMPLE_EPOCH = 1.2e-4      # ~0,4 s untuk 340 sampel x 10 epoch pada speed 1
NOISE_RHO = 0.8                    # persistensi noise antar ronde (AR(1))
NOISE_SIGMA = 0.10                 # besar noise log-normal
REGIME_PERIOD = 5                  # ronde per fase kondisi
REGIME_FRAC = 0.30                 # fraksi klien terkena guncangan per fase
LATENCY_SHOCK = 4.0                # pengali latensi saat link memburuk
POWER_SHOCK = 2.5                  # pengali daya saat perangkat boros
