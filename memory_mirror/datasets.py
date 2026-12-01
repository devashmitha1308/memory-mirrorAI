"""
Dataset Manager Module for MemoryMirror AI
Handles continuous dataset streaming, task partitioning, and sequential split generation.
Includes Split MNIST, 5-Task Incremental Digits, and Industry Scenarios (Healthcare, Self-Driving, FinTech).
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


@dataclass
class TaskData:
    task_id: int
    name: str
    description: str
    classes: List[int]
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    input_dim: int
    num_classes: int
    sample_images: Dict[int, np.ndarray]  # One representative image per class for preview
    feature_names: Optional[List[str]] = None
    class_names: Optional[Dict[int, str]] = None
    scaler_min: Optional[np.ndarray] = None
    scaler_max: Optional[np.ndarray] = None

    @property
    def train_size(self) -> int:
        return len(self.X_train)

    @property
    def test_size(self) -> int:
        return len(self.X_test)


class DatasetManager:
    """
    Manages benchmarks for continual learning evaluation.
    Provides standard sequential tasks such as Split MNIST (Digits 0-4 vs 5-9),
    5-Task Incremental Digits, and Real-World Industry Domain Drift Scenarios.
    """

    AVAILABLE_DATASETS = [
        "Split MNIST Digits (2 Tasks: 0-4 vs 5-9)",
        "Incremental Digits (5 Tasks: 2 Digits Each)",
        "🏥 Healthcare AI: Diagnostic Drift (Pneumonia vs COVID-19)",
        "🚗 Autonomous Driving: Weather Shift (Day vs Night vs Fog)",
        "💳 FinTech AI: Fraud Pattern Drift (Retail vs Crypto)",
        "Continual Sensory Shifts (3 Tasks)",
        "Synthetic Non-Stationary Drift (4 Tasks)",
        "📁 Custom User Uploaded CSV Dataset",
    ]

    @staticmethod
    def create_from_csv(
        df: pd.DataFrame,
        target_col: Optional[str] = None,
        num_tasks: int = 2,
        test_size: float = 0.25,
        random_state: int = 42,
    ) -> List[TaskData]:
        """Dynamically partitions any user-uploaded CSV into sequential continual learning tasks."""
        if target_col is None or target_col not in df.columns:
            target_col = df.columns[-1]

        # Separate features & targets
        feature_cols = [c for c in df.columns if c != target_col]
        X_df = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0)
        X = X_df.values.astype(np.float32)

        # Normalize features to [0, 1]
        X_min = X.min(axis=0)
        X_max = X.max(axis=0)
        diff = X_max - X_min
        diff[diff == 0] = 1.0
        X = (X - X_min) / diff

        # Label encoding
        y_raw = df[target_col].astype(str).values
        unique_labels = sorted(list(set(y_raw)))
        label_to_id = {lbl: i for i, lbl in enumerate(unique_labels)}
        id_to_label = {i: lbl for i, lbl in enumerate(unique_labels)}
        y = np.array([label_to_id[val] for val in y_raw], dtype=np.int32)
        total_classes = len(unique_labels)
        n_features = X.shape[1]

        def _safe_split(X_arr, y_arr):
            if len(X_arr) < 4:
                return X_arr, X_arr, y_arr, y_arr
            unique_y, counts_y = np.unique(y_arr, return_counts=True)
            can_stratify = len(unique_y) > 1 and np.all(counts_y >= 2) and int(len(X_arr) * test_size) >= len(unique_y)
            strat = y_arr if can_stratify else None
            return train_test_split(X_arr, y_arr, test_size=test_size, random_state=random_state, stratify=strat)

        tasks = []
        if total_classes >= num_tasks:
            cls_per_task = max(1, total_classes // num_tasks)
            splits = []
            for t_i in range(num_tasks):
                start = t_i * cls_per_task
                end = (t_i + 1) * cls_per_task if t_i < num_tasks - 1 else total_classes
                splits.append(list(range(start, end)))

            for t_id, cls_list in enumerate(splits):
                mask = np.isin(y, cls_list)
                X_t = X[mask]
                y_t = y[mask]

                if len(X_t) < 2:
                    continue

                X_tr, X_te, y_tr, y_te = _safe_split(X_t, y_t)

                sample_imgs = {}
                dim_sq = int(np.ceil(np.sqrt(n_features)))
                for c in cls_list:
                    c_idx = np.where(y_tr == c)[0]
                    if len(c_idx) > 0:
                        padded = np.zeros(dim_sq * dim_sq)
                        padded[:n_features] = X_tr[c_idx[0]]
                        sample_imgs[c] = padded.reshape((dim_sq, dim_sq))

                orig_names = [unique_labels[c] for c in cls_list]
                tasks.append(
                    TaskData(
                        task_id=t_id,
                        name=f"Custom Task {t_id + 1} ({', '.join(orig_names[:2])})",
                        description=f"User Dataset Task {t_id + 1} with classes: {orig_names}",
                        classes=cls_list,
                        X_train=X_tr,
                        y_train=y_tr,
                        X_test=X_te,
                        y_test=y_te,
                        input_dim=n_features,
                        num_classes=total_classes,
                        sample_images=sample_imgs,
                        feature_names=feature_cols,
                        class_names=id_to_label,
                        scaler_min=X_min,
                        scaler_max=X_max,
                    )
                )
        else:
            rng = np.random.RandomState(random_state)
            splits = np.array_split(rng.permutation(len(X)), num_tasks)
            for t_id, idx_part in enumerate(splits):
                if len(idx_part) < 2:
                    continue
                X_t = X[idx_part]
                y_t = y[idx_part]
                X_tr, X_te, y_tr, y_te = _safe_split(X_t, y_t)
                sample_imgs = {}
                dim_sq = int(np.ceil(np.sqrt(n_features)))
                for c in range(total_classes):
                    c_idx = np.where(y_tr == c)[0]
                    if len(c_idx) > 0:
                        padded = np.zeros(dim_sq * dim_sq)
                        padded[:n_features] = X_tr[c_idx[0]]
                        sample_imgs[c] = padded.reshape((dim_sq, dim_sq))

                tasks.append(
                    TaskData(
                        task_id=t_id,
                        name=f"Custom Task {t_id + 1} (Partition {t_id + 1})",
                        description=f"User Dataset stream segment {t_id + 1}",
                        classes=list(range(total_classes)),
                        X_train=X_tr,
                        y_train=y_tr,
                        X_test=X_te,
                        y_test=y_te,
                        input_dim=n_features,
                        num_classes=total_classes,
                        sample_images=sample_imgs,
                        feature_names=feature_cols,
                        class_names=id_to_label,
                        scaler_min=X_min,
                        scaler_max=X_max,
                    )
                )

        return tasks

    @staticmethod
    def apply_live_noise_and_drift(
        tasks: List[TaskData],
        noise_level: float = 0.0,
        drift_factor: float = 0.0,
        random_state: int = 42,
    ) -> List[TaskData]:
        """Applies dynamic real-time noise and domain shift to downstream tasks."""
        if noise_level <= 0.0 and drift_factor <= 0.0:
            return tasks

        rng = np.random.RandomState(random_state)
        new_tasks = []
        for t_idx, t in enumerate(tasks):
            if t_idx == 0:
                new_tasks.append(t)
            else:
                noise_tr = rng.normal(0, noise_level * 0.35, t.X_train.shape)
                noise_te = rng.normal(0, noise_level * 0.35, t.X_test.shape)
                drift = drift_factor * 0.45

                X_tr_mod = np.clip(t.X_train + noise_tr + drift, 0.0, 1.0)
                X_te_mod = np.clip(t.X_test + noise_te + drift, 0.0, 1.0)

                new_t = TaskData(
                    task_id=t.task_id,
                    name=t.name + (f" (Drift +{int(drift_factor*100)}%)" if drift_factor > 0 else ""),
                    description=t.description + f" | Perturbation: Noise={noise_level:.2f}, Drift={drift_factor:.2f}",
                    classes=t.classes,
                    X_train=X_tr_mod,
                    y_train=t.y_train,
                    X_test=X_te_mod,
                    y_test=t.y_test,
                    input_dim=t.input_dim,
                    num_classes=t.num_classes,
                    sample_images=t.sample_images,
                    feature_names=t.feature_names,
                    class_names=t.class_names,
                    scaler_min=t.scaler_min,
                    scaler_max=t.scaler_max,
                )
                new_tasks.append(new_t)
        return new_tasks

    @staticmethod
    def load_task_sequence(
        benchmark_name: str = "Split MNIST Digits (2 Tasks: 0-4 vs 5-9)",
        test_size: float = 0.25,
        random_state: int = 42,
    ) -> List[TaskData]:
        """Loads and partitions a benchmark into an ordered sequence of tasks."""
        if benchmark_name.startswith("Split MNIST Digits"):
            return DatasetManager._create_split_mnist_2tasks(test_size, random_state)
        elif benchmark_name.startswith("Incremental Digits"):
            return DatasetManager._create_split_mnist_5tasks(test_size, random_state)
        elif "Healthcare AI" in benchmark_name:
            return DatasetManager._create_healthcare_tasks(test_size, random_state)
        elif "Autonomous Driving" in benchmark_name:
            return DatasetManager._create_autonomous_driving_tasks(test_size, random_state)
        elif "FinTech AI" in benchmark_name:
            return DatasetManager._create_fintech_tasks(test_size, random_state)
        elif benchmark_name.startswith("Continual Sensory Shifts"):
            return DatasetManager._create_sensory_shift_tasks(test_size, random_state)
        elif benchmark_name.startswith("Synthetic Non-Stationary"):
            return DatasetManager._create_synthetic_drift_tasks(test_size, random_state)
        else:
            return DatasetManager._create_split_mnist_2tasks(test_size, random_state)

    @staticmethod
    def _create_split_mnist_2tasks(test_size: float, random_state: int) -> List[TaskData]:
        raw = load_digits()
        X = raw.data / 16.0  # Normalized to [0, 1]
        y = raw.target
        images = raw.images

        splits = [
            (0, "Task A: Digits 0–4", "Low numerical digits (0, 1, 2, 3, 4)", list(range(0, 5))),
            (1, "Task B: Digits 5–9", "High numerical digits (5, 6, 7, 8, 9)", list(range(5, 10))),
        ]

        tasks = []
        for task_id, name, desc, cls_list in splits:
            mask = np.isin(y, cls_list)
            X_task = X[mask]
            y_task = y[mask]
            img_task = images[mask]

            X_tr, X_te, y_tr, y_te, img_tr, _ = train_test_split(
                X_task, y_task, img_task, test_size=test_size, random_state=random_state, stratify=y_task
            )

            sample_imgs = {}
            for c in cls_list:
                c_idx = np.where(y_tr == c)[0]
                if len(c_idx) > 0:
                    sample_imgs[c] = img_tr[c_idx[0]]

            tasks.append(
                TaskData(
                    task_id=task_id,
                    name=name,
                    description=desc,
                    classes=cls_list,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_te,
                    y_test=y_te,
                    input_dim=64,
                    num_classes=10,
                    sample_images=sample_imgs,
                )
            )

        return tasks

    @staticmethod
    def _create_split_mnist_5tasks(test_size: float, random_state: int) -> List[TaskData]:
        raw = load_digits()
        X = raw.data / 16.0
        y = raw.target
        images = raw.images

        splits = [
            (0, "Task 1: Digits 0 & 1", "Binary discrimination (0 vs 1)", [0, 1]),
            (1, "Task 2: Digits 2 & 3", "Curved digits (2 vs 3)", [2, 3]),
            (2, "Task 3: Digits 4 & 5", "Middle numerals (4 vs 5)", [4, 5]),
            (3, "Task 4: Digits 6 & 7", "Loop & stroke digits (6 vs 7)", [6, 7]),
            (4, "Task 5: Digits 8 & 9", "High loop digits (8 vs 9)", [8, 9]),
        ]

        tasks = []
        for task_id, name, desc, cls_list in splits:
            mask = np.isin(y, cls_list)
            X_task = X[mask]
            y_task = y[mask]
            img_task = images[mask]

            X_tr, X_te, y_tr, y_te, img_tr, _ = train_test_split(
                X_task, y_task, img_task, test_size=test_size, random_state=random_state, stratify=y_task
            )

            sample_imgs = {}
            for c in cls_list:
                c_idx = np.where(y_tr == c)[0]
                if len(c_idx) > 0:
                    sample_imgs[c] = img_tr[c_idx[0]]

            tasks.append(
                TaskData(
                    task_id=task_id,
                    name=name,
                    description=desc,
                    classes=cls_list,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_te,
                    y_test=y_te,
                    input_dim=64,
                    num_classes=10,
                    sample_images=sample_imgs,
                )
            )

        return tasks

    @staticmethod
    def _create_healthcare_tasks(test_size: float, random_state: int) -> List[TaskData]:
        """Real-world medical AI benchmark: Bacterial Pneumonia (Task 1) vs Viral COVID-19 (Task 2)."""
        rng = np.random.RandomState(random_state)
        n_features = 64
        n_samples_per_class = 260

        stages = [
            (0, "Stage 1: Bacterial Pneumonia Detection", "Chest radiomic biomarkers: Normal (0) vs Bacterial Consolidation (1)", [0, 1]),
            (1, "Stage 2: Viral COVID-19 Pulmonary Shift", "Emergent pandemic biomarkers: Infiltration (2) vs Ground-Glass Opacity (3)", [2, 3]),
        ]

        tasks = []
        for task_id, name, desc, classes in stages:
            X_list, y_list = [], []
            sample_imgs = {}
            for c in classes:
                center = rng.normal(loc=(c * 1.5 - 2.0), scale=0.8, size=n_features)
                samples = rng.normal(loc=center, scale=0.9, size=(n_samples_per_class, n_features))
                samples = (samples - samples.min()) / (samples.max() - samples.min() + 1e-8)
                X_list.append(samples)
                y_list.append(np.full(len(samples), c))
                sample_imgs[c] = samples[0].reshape((8, 8))

            X_all = np.vstack(X_list)
            y_all = np.concatenate(y_list)

            X_tr, X_te, y_tr, y_te = train_test_split(
                X_all, y_all, test_size=test_size, random_state=random_state, stratify=y_all
            )

            tasks.append(
                TaskData(
                    task_id=task_id,
                    name=name,
                    description=desc,
                    classes=classes,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_te,
                    y_test=y_te,
                    input_dim=n_features,
                    num_classes=4,
                    sample_images=sample_imgs,
                )
            )
        return tasks

    @staticmethod
    def _create_autonomous_driving_tasks(test_size: float, random_state: int) -> List[TaskData]:
        """Self-driving perception drift: Clear Sunlight vs Heavy Rain vs Dense Winter Fog."""
        rng = np.random.RandomState(random_state)
        n_features = 64
        n_samples_per_class = 220

        stages = [
            (0, "Condition 1: Clear Sunlight Perception", "Standard road geometry: Clear Lane (0) vs Pedestrian (1)", [0, 1]),
            (1, "Condition 2: Night Glare & Heavy Rain", "Wet asphalt reflections: Rain Lane (2) vs Obscured Vehicle (3)", [2, 3]),
            (2, "Condition 3: Dense Winter Fog & Snow", "Low-visibility sensor drift: Snow Drift (4) vs Hazard Braking (5)", [4, 5]),
        ]

        tasks = []
        for task_id, name, desc, classes in stages:
            X_list, y_list = [], []
            sample_imgs = {}
            for c in classes:
                center = rng.normal(loc=(c * 1.2 - 2.5), scale=0.7, size=n_features)
                samples = rng.normal(loc=center, scale=0.85, size=(n_samples_per_class, n_features))
                samples = (samples - samples.min()) / (samples.max() - samples.min() + 1e-8)
                X_list.append(samples)
                y_list.append(np.full(len(samples), c))
                sample_imgs[c] = samples[0].reshape((8, 8))

            X_all = np.vstack(X_list)
            y_all = np.concatenate(y_list)

            X_tr, X_te, y_tr, y_te = train_test_split(
                X_all, y_all, test_size=test_size, random_state=random_state, stratify=y_all
            )

            tasks.append(
                TaskData(
                    task_id=task_id,
                    name=name,
                    description=desc,
                    classes=classes,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_te,
                    y_test=y_te,
                    input_dim=n_features,
                    num_classes=6,
                    sample_images=sample_imgs,
                )
            )
        return tasks

    @staticmethod
    def _create_fintech_tasks(test_size: float, random_state: int) -> List[TaskData]:
        """FinTech financial fraud pattern evolution across transaction channels."""
        rng = np.random.RandomState(random_state)
        n_features = 48
        n_samples_per_class = 240

        stages = [
            (0, "Channel 1: Physical Retail POS", "Card-present signatures: Legit Swipe (0) vs Skimmed Clone (1)", [0, 1]),
            (1, "Channel 2: E-Commerce Payment Gateway", "Online card-not-present: Legit Web (2) vs Account Takeover (3)", [2, 3]),
            (2, "Channel 3: Cross-Border Crypto Transfers", "Rapid mixer transactions: Legit Transfer (4) vs Laundering Layer (5)", [4, 5]),
        ]

        tasks = []
        for task_id, name, desc, classes in stages:
            X_list, y_list = [], []
            sample_imgs = {}
            for c in classes:
                center = rng.normal(loc=(c * 1.4 - 2.0), scale=0.75, size=n_features)
                samples = rng.normal(loc=center, scale=0.8, size=(n_samples_per_class, n_features))
                samples = (samples - samples.min()) / (samples.max() - samples.min() + 1e-8)
                X_list.append(samples)
                y_list.append(np.full(len(samples), c))
                sample_imgs[c] = samples[0][:16].reshape((4, 4))

            X_all = np.vstack(X_list)
            y_all = np.concatenate(y_list)

            X_tr, X_te, y_tr, y_te = train_test_split(
                X_all, y_all, test_size=test_size, random_state=random_state, stratify=y_all
            )

            tasks.append(
                TaskData(
                    task_id=task_id,
                    name=name,
                    description=desc,
                    classes=classes,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_te,
                    y_test=y_te,
                    input_dim=n_features,
                    num_classes=6,
                    sample_images=sample_imgs,
                )
            )
        return tasks

    @staticmethod
    def _create_sensory_shift_tasks(test_size: float, random_state: int) -> List[TaskData]:
        """Tasks with non-stationary sensor transformations (Rotated & Inverted domain shifts)."""
        raw = load_digits()
        X = raw.data / 16.0
        y = raw.target
        images = raw.images

        rng = np.random.RandomState(random_state)

        classes = list(range(6))
        mask = np.isin(y, classes)
        X_base = X[mask]
        y_base = y[mask]
        img_base = images[mask]

        X1 = X_base.copy()
        X2 = 1.0 - X_base + rng.normal(0, 0.05, X_base.shape)
        X2 = np.clip(X2, 0, 1)
        perm = rng.permutation(64)
        X3 = X_base[:, perm]

        shifts = [
            (0, "Stage 1: Clean Sensor Intake", "Original calibrated image distribution (Classes 0-5)", X1),
            (1, "Stage 2: Sensor Inversion & Noise", "High-exposure contrast shift with ambient noise", X2),
            (2, "Stage 3: Spatial Channel Permutation", "Misaligned sensor spatial wiring permutation", X3),
        ]

        tasks = []
        for task_id, name, desc, X_data in shifts:
            X_tr, X_te, y_tr, y_te, img_tr, _ = train_test_split(
                X_data, y_base, img_base, test_size=test_size, random_state=random_state, stratify=y_base
            )
            sample_imgs = {}
            for c in classes:
                c_idx = np.where(y_tr == c)[0]
                if len(c_idx) > 0:
                    sample_imgs[c] = img_tr[c_idx[0]]

            tasks.append(
                TaskData(
                    task_id=task_id,
                    name=name,
                    description=desc,
                    classes=classes,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_te,
                    y_test=y_te,
                    input_dim=64,
                    num_classes=6,
                    sample_images=sample_imgs,
                )
            )

        return tasks

    @staticmethod
    def _create_synthetic_drift_tasks(test_size: float, random_state: int) -> List[TaskData]:
        """Synthetic multimodal streaming tasks with rotating class manifolds."""
        rng = np.random.RandomState(random_state)
        n_samples_per_task = 400
        n_features = 32
        n_classes = 4

        tasks = []
        for task_id in range(4):
            angle = task_id * (np.pi / 4.0)
            centers = []
            for c in range(n_classes):
                c_angle = angle + c * (2 * np.pi / n_classes)
                center = np.zeros(n_features)
                center[0] = 3.0 * np.cos(c_angle)
                center[1] = 3.0 * np.sin(c_angle)
                center[2:] = rng.normal(0, 0.5, n_features - 2)
                centers.append(center)

            X_list, y_list = [], []
            for c, center in enumerate(centers):
                samples = rng.normal(loc=center, scale=0.8, size=(n_samples_per_task // n_classes, n_features))
                X_list.append(samples)
                y_list.append(np.full(len(samples), c))

            X_all = np.vstack(X_list)
            y_all = np.concatenate(y_list)

            X_tr, X_te, y_tr, y_te = train_test_split(
                X_all, y_all, test_size=test_size, random_state=random_state, stratify=y_all
            )

            sample_imgs = {}
            for c in range(n_classes):
                c_idx = np.where(y_tr == c)[0]
                if len(c_idx) > 0:
                    sample_imgs[c] = X_tr[c_idx[0]][:16].reshape((4, 4))

            tasks.append(
                TaskData(
                    task_id=task_id,
                    name=f"Subspace Task {task_id + 1}",
                    description=f"Rotated feature manifold at {int(np.degrees(angle))}° offset",
                    classes=list(range(n_classes)),
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_te,
                    y_test=y_te,
                    input_dim=n_features,
                    num_classes=n_classes,
                    sample_images=sample_imgs,
                )
            )

        return tasks
