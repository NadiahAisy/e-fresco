
"""
dataset.py
==========
Memuat dataset UCI HAR dan membentuk client Federated Learning.

Ketentuan penelitian:
1. Satu client mewakili tepat satu subject.
2. Hanya subject dari official training set yang menjadi client.
3. Subject testing tidak digunakan dalam pelatihan lokal.
4. ID client ditetapkan secara deterministik berdasarkan urutan
   subject training yang menaik.
5. Pembagian subject tidak diacak ulang untuk setiap metode.
6. Jumlah sampel lokal boleh berbeda antar-client.

Struktur dataset:
data/
└── UCI HAR Dataset/
    ├── train/
    │   ├── X_train.txt
    │   ├── y_train.txt
    │   └── subject_train.txt
    └── test/
        ├── X_test.txt
        ├── y_test.txt
        └── subject_test.txt
"""

from pathlib import Path

import numpy as np

from config import (
    DATA_DIR,
    NUM_FEATURES,
    NUM_CLASSES,
    RANDOM_SEED,
    TRAIN_SAMPLES,
    TEST_SAMPLES,
)


# ============================================================
# 1. KONFIGURASI DATASET
# ============================================================

DATASET_DIR = Path(DATA_DIR) / "UCI HAR Dataset"

TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"

EXPECTED_TRAIN_SUBJECTS = 21
EXPECTED_TEST_SUBJECTS = 9


# ============================================================
# 2. MEMUAT DATASET
# ============================================================

def load_uci_har(dataset_dir=DATASET_DIR):
    """
    Memuat official training set dan testing set UCI HAR.

    Returns
    -------
    X_train : np.ndarray, shape (7352, 561)
    y_train : np.ndarray, shape (7352,), label 0-5
    subject_train : np.ndarray, shape (7352,)

    X_test : np.ndarray, shape (2947, 561)
    y_test : np.ndarray, shape (2947,), label 0-5
    subject_test : np.ndarray, shape (2947,)
    """
    dataset_dir = Path(dataset_dir)

    train_dir = dataset_dir / "train"
    test_dir = dataset_dir / "test"

    file_paths = {
        "X_train": train_dir / "X_train.txt",
        "y_train": train_dir / "y_train.txt",
        "subject_train": train_dir / "subject_train.txt",
        "X_test": test_dir / "X_test.txt",
        "y_test": test_dir / "y_test.txt",
        "subject_test": test_dir / "subject_test.txt",
    }

    missing_files = [
        str(path)
        for path in file_paths.values()
        if not path.is_file()
    ]

    if missing_files:
        message = (
            "File dataset UCI HAR tidak lengkap.\n"
            "Pastikan folder dataset berada di:\n"
            f"{dataset_dir}\n\n"
            "File yang tidak ditemukan:\n"
            + "\n".join(missing_files)
        )
        raise FileNotFoundError(message)

    # Memuat fitur dan metadata subjek.
    X_train = np.loadtxt(
        file_paths["X_train"], dtype=np.float32
    )
    y_train = np.loadtxt(
        file_paths["y_train"], dtype=np.int64
    )
    subject_train = np.loadtxt(
        file_paths["subject_train"], dtype=np.int64
    )

    X_test = np.loadtxt(
        file_paths["X_test"], dtype=np.float32
    )
    y_test = np.loadtxt(
        file_paths["y_test"], dtype=np.int64
    )
    subject_test = np.loadtxt(
        file_paths["subject_test"], dtype=np.int64
    )

    # UCI HAR menggunakan label aktivitas 1 sampai 6.
    # Konversi menjadi 0 sampai 5 untuk indeks kelas model.
    y_train = y_train - 1
    y_test = y_test - 1

    validate_dataset(
        X_train=X_train,
        y_train=y_train,
        subject_train=subject_train,
        X_test=X_test,
        y_test=y_test,
        subject_test=subject_test,
    )

    return (
        X_train,
        y_train,
        subject_train,
        X_test,
        y_test,
        subject_test,
    )


# ============================================================
# 3. VALIDASI DATASET
# ============================================================

def validate_dataset(
    X_train,
    y_train,
    subject_train,
    X_test,
    y_test,
    subject_test,
):
    """
    Memvalidasi dimensi data, jumlah sampel, label, dan subject.

    Akan memunculkan ValueError jika ditemukan ketidaksesuaian.
    """

    arrays = {
        "X_train": X_train,
        "y_train": y_train,
        "subject_train": subject_train,
        "X_test": X_test,
        "y_test": y_test,
        "subject_test": subject_test,
    }

    for name, array in arrays.items():
        if len(array) == 0:
            raise ValueError(f"{name} tidak boleh kosong.")

    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ValueError("Matriks fitur harus berdimensi 2.")

    if X_train.shape[1] != NUM_FEATURES:
        raise ValueError(
            f"Fitur training seharusnya {NUM_FEATURES}, "
            f"tetapi ditemukan {X_train.shape[1]}."
        )

    if X_test.shape[1] != NUM_FEATURES:
        raise ValueError(
            f"Fitur testing seharusnya {NUM_FEATURES}, "
            f"tetapi ditemukan {X_test.shape[1]}."
        )

    if len(X_train) != len(y_train):
        raise ValueError("Jumlah X_train dan y_train berbeda.")

    if len(X_train) != len(subject_train):
        raise ValueError(
            "Jumlah sampel X_train dan subject_train berbeda."
        )

    if len(X_test) != len(y_test):
        raise ValueError("Jumlah X_test dan y_test berbeda.")

    if len(X_test) != len(subject_test):
        raise ValueError(
            "Jumlah sampel X_test dan subject_test berbeda."
        )

    if len(X_train) != TRAIN_SAMPLES:
        raise ValueError(
            f"Training seharusnya memiliki {TRAIN_SAMPLES} sampel, "
            f"tetapi ditemukan {len(X_train)}."
        )

    if len(X_test) != TEST_SAMPLES:
        raise ValueError(
            f"Testing seharusnya memiliki {TEST_SAMPLES} sampel, "
            f"tetapi ditemukan {len(X_test)}."
        )

    # Pastikan label sesuai dengan indeks kelas model.
    if not np.all((y_train >= 0) & (y_train < NUM_CLASSES)):
        raise ValueError(
            "Label training tidak sesuai dengan rentang kelas."
        )

    if not np.all((y_test >= 0) & (y_test < NUM_CLASSES)):
        raise ValueError(
            "Label testing tidak sesuai dengan rentang kelas."
        )

    train_subjects = np.unique(subject_train)
    test_subjects = np.unique(subject_test)

    if len(train_subjects) != EXPECTED_TRAIN_SUBJECTS:
        raise ValueError(
            f"Seharusnya terdapat {EXPECTED_TRAIN_SUBJECTS} "
            f"subject training, ditemukan {len(train_subjects)}."
        )

    if len(test_subjects) != EXPECTED_TEST_SUBJECTS:
        raise ValueError(
            f"Seharusnya terdapat {EXPECTED_TEST_SUBJECTS} "
            f"subject testing, ditemukan {len(test_subjects)}."
        )

    # Tidak boleh ada subject yang muncul di kedua bagian.
    overlap = set(train_subjects.tolist()).intersection(
        test_subjects.tolist()
    )

    if overlap:
        raise ValueError(
            "Ditemukan subject yang tumpang tindih antara "
            f"training dan testing: {sorted(overlap)}"
        )

    # Pemeriksaan tambahan terhadap nilai fitur.
    if not np.all(np.isfinite(X_train)):
        raise ValueError("X_train mengandung NaN atau nilai tak hingga.")

    if not np.all(np.isfinite(X_test)):
        raise ValueError("X_test mengandung NaN atau nilai tak hingga.")


# ============================================================
# 4. MEMBENTUK CLIENT: 1 CLIENT = 1 SUBJECT
# ============================================================

def split_clients_by_subject(
    X_train,
    y_train,
    subject_train,
    num_clients=None,
    seed=RANDOM_SEED,
):
    """
    Membentuk seluruh client berdasarkan subject training.

    Pemetaan:
        Client 1 -> subject training terkecil
        Client 2 -> subject training terkecil kedua
        ...
        Client 21 -> subject training terbesar

    Tidak ada penggabungan subject dan tidak ada pengacakan ulang.

    Parameters
    ----------
    X_train : np.ndarray
        Fitur official training set.
    y_train : np.ndarray
        Label official training set, indeks 0-5.
    subject_train : np.ndarray
        ID subject untuk setiap sampel training.
    num_clients : int atau None
        Jika None, bentuk semua client.
        Jika diberikan, nilainya harus sama dengan jumlah subject.
        Pemilihan subset kandidat dilakukan pada tahap eksperimen.
    seed : int
        Dipertahankan agar kompatibel dengan pemanggilan lama.
        Tidak digunakan untuk mengubah pemetaan subject.

    Returns
    -------
    clients : list of dict
        Setiap client berisi:
        client_id, subject_id, X, y, subjects, num_samples.
    """
    del seed  # Pemetaan client sengaja tidak bergantung pada seed.

    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    subject_train = np.asarray(subject_train)

    if X_train.ndim != 2:
        raise ValueError("X_train harus berupa matriks 2 dimensi.")

    if len(X_train) != len(y_train):
        raise ValueError("Jumlah X_train dan y_train berbeda.")

    if len(X_train) != len(subject_train):
        raise ValueError(
            "Jumlah X_train dan subject_train berbeda."
        )

    unique_subjects = np.sort(np.unique(subject_train))

    if num_clients is not None:
        if num_clients != len(unique_subjects):
            raise ValueError(
                "Definisi penelitian adalah satu client per subject. "
                f"Ditemukan {len(unique_subjects)} subject training, "
                f"sehingga jumlah client penuh harus "
                f"{len(unique_subjects)}. "
                "Bentuk seluruh client dahulu, lalu pilih kandidat "
                "client pada tahap eksperimen."
            )

    clients = []

    for client_id, subject_id in enumerate(
        unique_subjects, start=1
    ):
        mask = subject_train == subject_id

        client_X = X_train[mask].copy()
        client_y = y_train[mask].copy()

        if len(client_X) == 0:
            raise ValueError(
                f"Subject {subject_id} tidak memiliki sampel."
            )

        clients.append(
            {
                "client_id": int(client_id),
                "subject_id": int(subject_id),
                "X": client_X,
                "y": client_y,
                "subjects": [int(subject_id)],
                "num_samples": int(len(client_X)),
            }
        )

    # Pastikan semua sampel training terdistribusi tepat satu kali.
    total_client_samples = sum(
        client["num_samples"] for client in clients
    )

    if total_client_samples != len(X_train):
        raise RuntimeError(
            "Jumlah sampel setelah pembagian client tidak cocok."
        )

    return clients


# ============================================================
# 5. MEMILIH SUBSET KANDIDAT DENGAN URUTAN TETAP
# ============================================================

def select_candidate_clients(clients, num_clients):
    """
    Mengambil N client pertama dari daftar client yang sudah tetap.

    Fungsi ini cocok untuk S4:
        N = 3, 6, 10, 15, 20

    Karena daftar client tidak berubah, subset lebih kecil selalu
    menjadi bagian dari subset yang lebih besar.
    """
    if not clients:
        raise ValueError("Daftar client kosong.")

    if num_clients < 1 or num_clients > len(clients):
        raise ValueError(
            f"num_clients harus antara 1 dan {len(clients)}."
        )

    return list(clients[:num_clients])


# ============================================================
# 6. RINGKASAN DATASET DAN CLIENT
# ============================================================

def summarize_dataset(
    X_train,
    y_train,
    subject_train,
    X_test,
    y_test,
    subject_test,
):
    """Menampilkan ringkasan dataset training dan testing."""

    train_subjects = np.sort(np.unique(subject_train))
    test_subjects = np.sort(np.unique(subject_test))

    print("\nRINGKASAN DATASET UCI HAR")
    print("=" * 65)
    print(f"Jumlah fitur             : {X_train.shape[1]}")
    print(f"Jumlah kelas             : {NUM_CLASSES}")
    print()
    print(f"Sampel training          : {len(X_train)}")
    print(f"Jumlah subject training  : {len(train_subjects)}")
    print(f"Daftar subject training  : {train_subjects.tolist()}")
    print()
    print(f"Sampel testing           : {len(X_test)}")
    print(f"Jumlah subject testing   : {len(test_subjects)}")
    print(f"Daftar subject testing   : {test_subjects.tolist()}")
    print()
    print(
        "Subject overlap         :",
        sorted(set(train_subjects.tolist()).intersection(
            test_subjects.tolist()
        )),
    )
    print("=" * 65)


def summarize_clients(clients):
    """Menampilkan ID client, ID subject, dan jumlah sampel."""

    print("\nPEMETAAN CLIENT: 1 CLIENT = 1 SUBJECT")
    print("=" * 65)
    print(
        f"{'Client ID':<12}"
        f"{'Subject ID':<13}"
        f"{'Jumlah sampel':<16}"
    )
    print("-" * 65)

    total_samples = 0

    for client in clients:
        print(
            f"{client['client_id']:<12}"
            f"{client['subject_id']:<13}"
            f"{client['num_samples']:<16}"
        )
        total_samples += client["num_samples"]

    print("-" * 65)
    print(f"Jumlah client      : {len(clients)}")
    print(f"Total sampel lokal : {total_samples}")
    print("=" * 65)


# ============================================================
# 7. PENGUJIAN MANDIRI
# ============================================================

if __name__ == "__main__":
    (
        X_train,
        y_train,
        subject_train,
        X_test,
        y_test,
        subject_test,
    ) = load_uci_har()

    summarize_dataset(
        X_train,
        y_train,
        subject_train,
        X_test,
        y_test,
        subject_test,
    )

    clients = split_clients_by_subject(
        X_train,
        y_train,
        subject_train,
    )

    summarize_clients(clients)

    # Contoh subset kandidat untuk S1.
    s1_candidates = select_candidate_clients(
        clients,
        num_clients=3,
    )

    print("\nContoh kandidat S1 (N=3):")
    for client in s1_candidates:
        print(
            f"Client {client['client_id']} "
            f"-> Subject {client['subject_id']}"
        )

    # Contoh subset kandidat untuk S4.
    print("\nContoh jumlah kandidat S4:")
    for n_clients in [3, 6, 10, 15, 20]:
        candidates = select_candidate_clients(
            clients,
            num_clients=n_clients,
        )
        print(
            f"N={n_clients:>2}: "
            f"{len(candidates)} client tersedia"
        )

    print("\nDataset dan pemetaan client berhasil diverifikasi.")
