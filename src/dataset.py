"""Carga y transformación del dataset EMNIST Letters (26 clases, A-Z)."""

from __future__ import annotations

import gzip
import random
import shutil
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .config import CLASSES, DATA_DIR, ensure_directories
from .preprocessing import preprocess_pil_image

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
    """Transformaciones para entrenamiento con data augmentation afín enriquecido."""
    return transforms.Compose(
        [
            transforms.Lambda(fix_emnist_orientation),
            transforms.RandomAffine(
                degrees=12,
                translate=(0.09, 0.09),
                scale=(0.84, 1.15),
                shear=7,
                fill=0,
            ),
            transforms.ToTensor(),
        ]
    )


def get_synthetic_train_transform() -> transforms.Compose:
    """Aumento de datos para las muestras sintéticas ya orientadas (derechas)."""
    return transforms.Compose(
        [
            transforms.RandomAffine(
                degrees=12,
                translate=(0.08, 0.08),
                scale=(0.85, 1.14),
                shear=7,
                fill=0,
            ),
            transforms.ToTensor(),
        ]
    )


_WINDOWS_FONTS = (
    "arial.ttf", "arialbd.ttf", "segoeui.ttf", "segoeuib.ttf",
    "calibri.ttf", "calibrib.ttf", "verdana.ttf", "verdanab.ttf",
    "tahoma.ttf", "tahomabd.ttf", "consola.ttf", "consolab.ttf",
    "trebuc.ttf", "trebucbd.ttf", "comic.ttf", "comicbd.ttf",
    "cour.ttf", "courbd.ttf", "georgia.ttf", "georgiab.ttf",
    "cambriab.ttf", "impact.ttf", "lucon.ttf", "candara.ttf",
)


def _discover_system_fonts() -> list[Path]:
    font_dir = Path("C:/Windows/Fonts")
    found = [font_dir / f for f in _WINDOWS_FONTS if (font_dir / f).exists()]
    return found


class SyntheticUppercaseDataset(Dataset):
    """Dataset de refuerzo con letras mayúsculas A-Z en múltiples fuentes y grosores.

    Amplía la base de conocimiento de EMNIST Letters (que mezcla mayúsculas y minúsculas)
    para mejorar la precisión sobre trazos en imprenta mayúscula dibujados con mouse.
    Se cachea en `data/synthetic_uppercase_28x28.pt` para reutilización inmediata.
    """

    def __init__(
        self,
        samples_per_class: int = 600,
        seed: int = 42,
        transform: transforms.Compose | None = None,
    ) -> None:
        ensure_directories()
        self.transform = transform or get_synthetic_train_transform()
        cache_path = DATA_DIR / f"synthetic_uppercase_{samples_per_class}_s{seed}.pt"

        if cache_path.exists():
            payload = torch.load(cache_path, map_location="cpu", weights_only=True)
            self.images: torch.Tensor = payload["images"]  # uint8 (N, 28, 28)
            self.labels: torch.Tensor = payload["labels"]  # int64 (N,)
        else:
            self.images, self.labels = self._generate(samples_per_class, seed)
            torch.save({"images": self.images, "labels": self.labels}, cache_path)

    def _generate(self, samples_per_class: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)
        font_paths = _discover_system_fonts()
        loaded_fonts: list[ImageFont.FreeTypeFont] = []
        for fp in font_paths:
            for sz in (74, 88, 102):
                try:
                    loaded_fonts.append(ImageFont.truetype(str(fp), size=sz))
                except OSError:
                    continue

        if not loaded_fonts:
            return torch.zeros((0, 28, 28), dtype=torch.uint8), torch.zeros((0,), dtype=torch.int64)

        print(
            f"Generando base de refuerzo en mayúsculas A-Z "
            f"({samples_per_class} x 26 = {samples_per_class * 26:,} muestras con {len(font_paths)} fuentes)..."
        )
        imgs_list: list[np.ndarray] = []
        labels_list: list[int] = []

        for cls_idx, letter in enumerate(CLASSES):
            for _ in range(samples_per_class):
                font = rng.choice(loaded_fonts)
                canvas = Image.new("L", (140, 140), color=0)
                draw = ImageDraw.Draw(canvas)
                bbox = draw.textbbox((0, 0), letter, font=font)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                tx = (140 - tw) // 2 - bbox[0]
                ty = (140 - th) // 2 - bbox[1]
                draw.text((tx, ty), letter, fill=255, font=font)

                # Variar proporción horizontal/vertical para simular trazos más anchos o angostos
                aspect_x = rng.uniform(0.78, 1.22)
                aspect_y = rng.uniform(0.84, 1.16)
                nw = max(24, int(round(140 * aspect_x)))
                nh = max(24, int(round(140 * aspect_y)))
                canvas = canvas.resize((nw, nh), resample=Image.Resampling.BILINEAR)

                # Variar grosor de trazo (engrosar o afinar como distintos pinceles de mouse)
                thickness_roll = rng.random()
                if thickness_roll < 0.35:
                    canvas = canvas.filter(ImageFilter.MaxFilter(size=3))
                elif thickness_roll < 0.50:
                    canvas = canvas.filter(ImageFilter.MaxFilter(size=5))
                elif thickness_roll < 0.65:
                    canvas = canvas.filter(ImageFilter.MinFilter(size=3))

                # Leve rotación natural de escritura manual
                angle = rng.uniform(-11.0, 11.0)
                canvas = canvas.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=0)

                # Procesar con el mismo pipeline exacto 28x28 usado en la app
                arr_28 = preprocess_pil_image(canvas, auto_invert=False)
                # Leve variación de intensidad tipo trazo real
                noise = np_rng.normal(0.0, 0.015, size=arr_28.shape).astype(np.float32)
                arr_28 = np.clip(arr_28 + noise * (arr_28 > 0.05), 0.0, 1.0)
                imgs_list.append((arr_28 * 255.0).round().astype(np.uint8))
                labels_list.append(cls_idx)

        images_t = torch.from_numpy(np.stack(imgs_list, axis=0))
        labels_t = torch.tensor(labels_list, dtype=torch.int64)
        return images_t, labels_t

    def __len__(self) -> int:
        return int(self.labels.size(0))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_pil = Image.fromarray(self.images[idx].numpy(), mode="L")
        tensor = self.transform(img_pil)
        return tensor, int(self.labels[idx].item())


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


def get_dataloaders(
    batch_size: int = 128,
    download: bool = True,
    use_uppercase_boost: bool = True,
    synthetic_per_class: int = 600,
) -> tuple[DataLoader, DataLoader]:
    """Construye DataLoaders de entrenamiento (EMNIST + refuerzo mayúsculas) y prueba."""
    train_ds, test_ds = get_emnist_datasets(download=download)

    if use_uppercase_boost and synthetic_per_class > 0:
        synth_ds = SyntheticUppercaseDataset(samples_per_class=synthetic_per_class, seed=42)
        if len(synth_ds) > 0:
            train_ds = ConcatDataset([train_ds, synth_ds])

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
