"""Carga y transformación del dataset EMNIST Letters (26 clases, A-Z)."""

from __future__ import annotations

import gzip
import random
import shutil
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .config import CLASSES, DATA_DIR, ensure_directories

_CACHED_TEST_DATASET: Dataset | None = None

# Mirror HTTPS estable (Hugging Face) con los 4 archivos oficiales IDX de EMNIST Letters (~23 MB)
_HF_EMNIST_BASE_URL = "https://huggingface.co/datasets/Royc30ne/emnist-letters/resolve/main"
_EMNIST_LETTERS_FILES = (
    "emnist-letters-train-images-idx3-ubyte",
    "emnist-letters-train-labels-idx1-ubyte",
    "emnist-letters-test-images-idx3-ubyte",
    "emnist-letters-test-labels-idx1-ubyte",
)


def ensure_emnist_letters_downloaded() -> Path:
    """Garantiza que los archivos IDX de EMNIST Letters existan en `data/EMNIST/raw/`.

    Descarga los 4 archivos oficiales de EMNIST Letters desde un mirror HTTPS
    confiable (Hugging Face) si aún no fueron descargados localmente, evitando
    caídas o certificados vencidos del servidor de NIST y ahorrando >500 MB.
    """
    ensure_directories()
    raw_dir = DATA_DIR / "EMNIST" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    missing = [name for name in _EMNIST_LETTERS_FILES if not (raw_dir / name).exists()]
    if not missing:
        return raw_dir

    print("Descargando EMNIST Letters (archivos oficiales IDX)...")
    for filename in missing:
        gz_name = f"{filename}.gz"
        gz_path = raw_dir / gz_name
        out_path = raw_dir / filename
        url = f"{_HF_EMNIST_BASE_URL}/{gz_name}"

        req = urllib.request.Request(url, headers={"User-Agent": "tfi-letras-emnist/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(gz_path, "wb") as dst:
            shutil.copyfileobj(resp, dst)

        with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        gz_path.unlink(missing_ok=True)
        print(f"  [OK] {filename}")

    return raw_dir


def fix_emnist_orientation(img: Image.Image) -> Image.Image:
    """Corrige la orientación original de EMNIST (transpuesta) a lectura normal.

    En EMNIST (formato MATLAB), las imágenes vienen rotadas y espejadas.
    Aplicar la transpuesta (intercambiar ejes X e Y) deja las letras derechas.
    """
    return img.transpose(Image.Transpose.TRANSPOSE)


def shift_emnist_label(label: int) -> int:
    """Convierte etiquetas EMNIST Letters de 1..26 a índices 0..25 (A..Z)."""
    return int(label) - 1


def get_train_transform() -> transforms.Compose:
    """Transformaciones para entrenamiento con data augmentation suave."""
    return transforms.Compose(
        [
            transforms.Lambda(fix_emnist_orientation),
            transforms.RandomAffine(
                degrees=10,
                translate=(0.08, 0.08),
                scale=(0.88, 1.12),
                fill=0,
            ),
            transforms.ToTensor(),
        ]
    )


def get_eval_transform() -> transforms.Compose:
    """Transformaciones deterministas para validación y evaluación."""
    return transforms.Compose(
        [
            transforms.Lambda(fix_emnist_orientation),
            transforms.ToTensor(),
        ]
    )


def get_emnist_datasets(download: bool = True) -> tuple[Dataset, Dataset]:
    """Devuelve los splits (train, test) de EMNIST Letters listos para PyTorch."""
    ensure_directories()
    if download:
        ensure_emnist_letters_downloaded()
    train_ds = datasets.EMNIST(
        root=str(DATA_DIR),
        split="letters",
        train=True,
        download=False,
        transform=get_train_transform(),
        target_transform=shift_emnist_label,
    )
    test_ds = datasets.EMNIST(
        root=str(DATA_DIR),
        split="letters",
        train=False,
        download=False,
        transform=get_eval_transform(),
        target_transform=shift_emnist_label,
    )
    return train_ds, test_ds


def get_dataloaders(batch_size: int = 128, download: bool = True) -> tuple[DataLoader, DataLoader]:
    """Construye DataLoaders de entrenamiento y prueba (compatibles con Windows)."""
    train_ds, test_ds = get_emnist_datasets(download=download)
    pin_mem = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_mem,
    )
    return train_loader, test_loader


def get_balanced_subset(dataset: Dataset, per_class: int = 50, seed: int = 42) -> Subset:
    """Selecciona un subconjunto determinista balanceado con `per_class` muestras por letra."""
    targets = getattr(dataset, "targets", None)
    if targets is None:
        raise ValueError("El dataset no expone el atributo 'targets'.")

    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, raw_label in enumerate(targets.tolist()):
        cls_idx = int(raw_label) - 1
        if 0 <= cls_idx < len(CLASSES):
            by_class[cls_idx].append(idx)

    rng = random.Random(seed)
    selected_indices: list[int] = []
    for cls_idx in range(len(CLASSES)):
        indices = by_class[cls_idx]
        rng.shuffle(indices)
        selected_indices.extend(indices[:per_class])

    return Subset(dataset, selected_indices)


def get_random_test_sample() -> tuple[np.ndarray, str]:
    """Obtiene una muestra aleatoria real del conjunto de prueba EMNIST Letters."""
    global _CACHED_TEST_DATASET
    if _CACHED_TEST_DATASET is None:
        ensure_emnist_letters_downloaded()
        _CACHED_TEST_DATASET = datasets.EMNIST(
            root=str(DATA_DIR),
            split="letters",
            train=False,
            download=False,
            transform=get_eval_transform(),
            target_transform=shift_emnist_label,
        )

    idx = random.randrange(len(_CACHED_TEST_DATASET))
    tensor_img, label_idx = _CACHED_TEST_DATASET[idx]
    arr_28x28 = tensor_img.squeeze(0).numpy().astype(np.float32)
    return arr_28x28, CLASSES[int(label_idx)]
