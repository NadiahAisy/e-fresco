
"""
model.py
========
Implementasi model Softmax Linear untuk Federated Learning.

Arsitektur:
    Input  : 561 fitur
    Output : 6 kelas aktivitas
    Hidden layer: Tidak ada

Jumlah parameter:
    Bobot  : 561 x 6 = 3366
    Bias   : 6
    Total  : 3372 parameter

Model menggunakan:
    - Softmax untuk probabilitas kelas
    - Cross-entropy untuk fungsi loss
    - Mini-batch gradient descent untuk training lokal
"""

import numpy as np

from config import (
    NUM_FEATURES,
    NUM_CLASSES,
    RANDOM_SEED,
    LOCAL_EPOCHS,
    LOCAL_BATCH_SIZE,
    LEARNING_RATE,
)


class SoftmaxLinear:
    """Model linear dengan softmax untuk klasifikasi multikelas."""

    def __init__(self, seed=RANDOM_SEED):
        """
        Inisialisasi parameter model.

        Parameter
        ---------
        seed : int
            Seed untuk inisialisasi bobot agar dapat direproduksi.
        """
        rng = np.random.default_rng(seed)

        # Matriks bobot: (jumlah fitur, jumlah kelas).
        self.W = rng.normal(
            loc=0.0,
            scale=0.01,
            size=(NUM_FEATURES, NUM_CLASSES),
        ).astype(np.float32)

        # Bias untuk setiap kelas.
        self.b = np.zeros(NUM_CLASSES, dtype=np.float32)

    # --------------------------------------------------------
    # PARAMETER MODEL
    # --------------------------------------------------------

    def get_parameters(self):
        """Mengambil salinan parameter model."""
        return {
            "W": self.W.copy(),
            "b": self.b.copy(),
        }

    def set_parameters(self, parameters):
        """Memuat parameter model dari hasil model lain atau FedAvg."""
        W = np.asarray(parameters["W"], dtype=np.float32)
        b = np.asarray(parameters["b"], dtype=np.float32)

        expected_W_shape = (NUM_FEATURES, NUM_CLASSES)
        expected_b_shape = (NUM_CLASSES,)

        if W.shape != expected_W_shape:
            raise ValueError(
                f"Bentuk W harus {expected_W_shape}, ditemukan {W.shape}."
            )

        if b.shape != expected_b_shape:
            raise ValueError(
                f"Bentuk b harus {expected_b_shape}, ditemukan {b.shape}."
            )

        if not np.all(np.isfinite(W)) or not np.all(np.isfinite(b)):
            raise ValueError("Parameter model mengandung NaN atau infinity.")

        self.W = W.copy()
        self.b = b.copy()

    def count_parameters(self):
        """Menghitung jumlah seluruh parameter model."""
        return int(self.W.size + self.b.size)

    def get_model_size_bytes(self):
        """
        Menghitung ukuran parameter dalam memori menggunakan
        representasi float32.
        """
        return int(self.W.nbytes + self.b.nbytes)

    # --------------------------------------------------------
    # FORWARD PASS
    # --------------------------------------------------------

    def logits(self, X):
        """Menghitung skor linear sebelum softmax."""
        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 2 or X.shape[1] != NUM_FEATURES:
            raise ValueError(
                f"X harus berbentuk (jumlah_sampel, {NUM_FEATURES})."
            )

        return X @ self.W + self.b

    @staticmethod
    def softmax(logits):
        """Mengubah skor menjadi probabilitas dengan softmax stabil."""
        shifted_logits = logits - np.max(
            logits, axis=1, keepdims=True
        )

        exp_logits = np.exp(shifted_logits)

        return exp_logits / np.sum(
            exp_logits, axis=1, keepdims=True
        )

    def predict_proba(self, X):
        """Menghasilkan probabilitas setiap kelas."""
        return self.softmax(self.logits(X))

    def predict(self, X):
        """Menghasilkan prediksi kelas dengan indeks 0 sampai 5."""
        return np.argmax(self.predict_proba(X), axis=1)

    # --------------------------------------------------------
    # LOSS DAN EVALUASI
    # --------------------------------------------------------

    @staticmethod
    def cross_entropy(probabilities, y):
        """Menghitung rata-rata cross-entropy."""
        y = np.asarray(y, dtype=np.int64)

        if probabilities.ndim != 2:
            raise ValueError("Probabilitas harus berupa matriks 2D.")

        if len(probabilities) != len(y):
            raise ValueError("Jumlah probabilitas dan label tidak sama.")

        if len(y) == 0:
            raise ValueError("Label tidak boleh kosong.")

        if np.any(y < 0) or np.any(y >= probabilities.shape[1]):
            raise ValueError("Label berada di luar rentang kelas.")

        correct_probabilities = probabilities[
            np.arange(len(y)), y
        ]

        eps = 1e-12

        return float(
            -np.mean(
                np.log(np.clip(correct_probabilities, eps, 1.0))
            )
        )

    def evaluate(self, X, y):
        """
        Mengevaluasi model pada data yang diberikan.

        Returns
        -------
        dict:
            loss     : rata-rata cross-entropy
            accuracy : proporsi prediksi benar, rentang 0-1
        """
        y = np.asarray(y, dtype=np.int64)

        probabilities = self.predict_proba(X)
        loss = self.cross_entropy(probabilities, y)
        predictions = np.argmax(probabilities, axis=1)

        accuracy = float(np.mean(predictions == y))

        return {
            "loss": loss,
            "accuracy": accuracy,
        }

    # --------------------------------------------------------
    # TRAINING LOKAL
    # --------------------------------------------------------

    def train_local(
        self,
        X,
        y,
        epochs=LOCAL_EPOCHS,
        batch_size=LOCAL_BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        seed=RANDOM_SEED,
    ):
        """
        Melatih model lokal menggunakan mini-batch gradient descent.

        Parameter model pada objek ini akan diperbarui langsung.

        Parameters
        ----------
        X : np.ndarray
            Fitur training lokal milik satu client.
        y : np.ndarray
            Label aktivitas dengan indeks 0 sampai 5.
        epochs : int
            Jumlah epoch lokal.
        batch_size : int
            Jumlah sampel dalam setiap mini-batch.
        learning_rate : float
            Laju pembelajaran.
        seed : int
            Seed untuk pengacakan urutan mini-batch.

        Returns
        -------
        dict:
            num_samples
            epochs
            mean_epoch_loss
            final_epoch_loss
            loss_rms_first_epoch
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)

        if X.ndim != 2 or X.shape[1] != NUM_FEATURES:
            raise ValueError(
                f"X harus memiliki {NUM_FEATURES} fitur."
            )

        if len(X) == 0:
            raise ValueError("Data training lokal tidak boleh kosong.")

        if len(X) != len(y):
            raise ValueError("Jumlah sampel X dan label y tidak sama.")

        if np.any(y < 0) or np.any(y >= NUM_CLASSES):
            raise ValueError("Label lokal berada di luar rentang kelas.")

        if epochs < 1:
            raise ValueError("epochs harus minimal 1.")

        if batch_size < 1:
            raise ValueError("batch_size harus minimal 1.")

        if learning_rate <= 0:
            raise ValueError("learning_rate harus lebih besar dari 0.")

        rng = np.random.default_rng(seed)
        n_samples = len(X)
        epoch_losses = []
        sumsq_first = 0.0

        for epoch_idx in range(epochs):
            # Urutan sampel diacak dalam setiap epoch.
            indices = rng.permutation(n_samples)

            total_epoch_loss = 0.0
            processed_samples = 0

            for start in range(0, n_samples, batch_size):
                batch_indices = indices[start:start + batch_size]

                X_batch = X[batch_indices]
                y_batch = y[batch_indices]

                # Forward pass.
                batch_logits = X_batch @ self.W + self.b
                probabilities = self.softmax(batch_logits)

                batch_loss = self.cross_entropy(
                    probabilities,
                    y_batch,
                )
                if epoch_idx == 0:
                    # ell: hanya MEMBACA probabilities; tidak menyentuh RNG maupun bobot.
                    p_true = probabilities[np.arange(len(y_batch)), y_batch]
                    per_sample = -np.log(np.clip(p_true.astype(np.float64), 1e-12, 1.0))
                    sumsq_first += float(np.sum(per_sample * per_sample))

                # Gradien cross-entropy terhadap logits.
                grad_logits = probabilities.copy()

                grad_logits[
                    np.arange(len(y_batch)), y_batch
                ] -= 1.0

                grad_logits /= len(y_batch)

                # Gradien bobot dan bias.
                grad_W = X_batch.T @ grad_logits
                grad_b = np.sum(grad_logits, axis=0)

                # Gradient descent.
                self.W -= learning_rate * grad_W
                self.b -= learning_rate * grad_b

                total_epoch_loss += batch_loss * len(y_batch)
                processed_samples += len(y_batch)

            average_epoch_loss = (
                total_epoch_loss / processed_samples
            )

            epoch_losses.append(float(average_epoch_loss))

        return {
            "num_samples": int(n_samples),
            "epochs": int(epochs),
            "mean_epoch_loss": float(np.mean(epoch_losses)),
            "final_epoch_loss": float(epoch_losses[-1]),
            "loss_rms_first_epoch": float(
                np.sqrt(sumsq_first / n_samples)
            ),
        }


# ============================================================
# PENGUJIAN MANDIRI
# ============================================================

if __name__ == "__main__":
    rng = np.random.default_rng(RANDOM_SEED)

    # Data sintetis hanya untuk memeriksa fungsi model.
    # Bukan hasil eksperimen UCI HAR.
    X_demo = rng.normal(
        size=(128, NUM_FEATURES)
    ).astype(np.float32)

    y_demo = rng.integers(
        low=0,
        high=NUM_CLASSES,
        size=128,
    )

    model = SoftmaxLinear()

    initial_metrics = model.evaluate(X_demo, y_demo)

    training_metrics = model.train_local(
        X_demo,
        y_demo,
        epochs=2,
        batch_size=32,
        learning_rate=LEARNING_RATE,
        seed=RANDOM_SEED,
    )

    final_metrics = model.evaluate(X_demo, y_demo)

    print("Model Softmax Linear berhasil diuji.")
    print(f"Jumlah parameter : {model.count_parameters()}")
    print(f"Ukuran parameter : {model.get_model_size_bytes()} byte")
    print(
        f"Ukuran parameter : "
        f"{model.get_model_size_bytes() / 1024:.2f} KiB"
    )
    print(f"Loss awal        : {initial_metrics['loss']:.4f}")
    print(f"Loss akhir       : {final_metrics['loss']:.4f}")
    print(f"Training         : {training_metrics}")
