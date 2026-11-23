"""Preprocesamiento de dibujos y archivos de imagen al formato EMNIST 28x28."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

from .config import IMAGE_SIZE


class EmptyDrawingError(ValueError):
    """Se lanza cuando el lienzo o la imagen no contiene ningún trazo visible."""


class InvalidImageError(ValueError):
    """Se lanza cuando el archivo cargado no es una imagen válida o está dañado."""


def _center_by_mass(arr: np.ndarray) -> np.ndarray:
    """Desplaza el carácter para alinear su centro de masa con el centro de 28x28.

    Sigue la misma convención que MNIST/EMNIST para mejorar la generalización
    cuando el usuario dibuja descentrado en el lienzo.
    """
    total = float(arr.sum())
    if total <= 0.0:
        return arr

    h, w = arr.shape
    ys, xs = np.indices((h, w))
    cy = float((ys * arr).sum() / total)
    cx = float((xs * arr).sum() / total)

    shift_y = int(round((h - 1) / 2.0 - cy))
    shift_x = int(round((w - 1) / 2.0 - cx))

    # Evitar recortar píxeles activos fuera de los bordes de la imagen 28x28
    active = np.argwhere(arr > 0.05)
    if active.size > 0:
        min_y, min_x = active.min(axis=0)
        max_y, max_x = active.max(axis=0)
        shift_y = max(-int(min_y), min(int(h - 1 - max_y), shift_y))
        shift_x = max(-int(min_x), min(int(w - 1 - max_x), shift_x))

    shifted = np.zeros_like(arr)
    src_y0 = max(0, -shift_y)
    src_y1 = min(h, h - shift_y)
    src_x0 = max(0, -shift_x)
    src_x1 = min(w, w - shift_x)

    dst_y0 = max(0, shift_y)
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x0 = max(0, shift_x)
    dst_x1 = dst_x0 + (src_x1 - src_x0)

    shifted[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
    return shifted


def preprocess_pil_image(
    pil_image: Image.Image,
    auto_invert: bool = False,
) -> np.ndarray:
    """Convierte una imagen PIL en una matriz 28x28 float32 en [0, 1] tipo EMNIST.

    Pasos:
    1. Conversión a escala de grises (fondo negro = 0, trazo blanco = 255).
    2. Inversión automática opcional (útil al cargar fotos/capturas con fondo blanco).
    3. Detección de caja delimitadora (bounding box) y validación de lienzo vacío.
    4. Escalado proporcional dentro de una caja de 20x20 píxeles (margen de 4 px).
    5. Suavizado ligero y centrado por centro de masa sobre un lienzo 28x28.
    """
    gray = pil_image.convert("L")
    arr = np.asarray(gray, dtype=np.float32)

    if auto_invert:
        # Si los bordes de la imagen son mayormente claros, asumimos fondo blanco
        border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        if float(np.median(border)) > 127.0:
            gray = ImageOps.invert(gray)
            arr = np.asarray(gray, dtype=np.float32)

    # Limpieza de ruido de fondo muy tenue (frecuente en fotos o JPG comprimidos)
    if auto_invert:
        bg_level = float(np.percentile(arr, 30))
        arr = np.clip(arr - bg_level, 0.0, 255.0)
        max_val = float(arr.max())
        if max_val > 0.0:
            arr = (arr / max_val) * 255.0

    # Verificar que exista un trazo real
    mask = arr > 20.0
    if not np.any(mask):
        raise EmptyDrawingError(
            "El lienzo está vacío. Dibujá una letra o cargá una imagen antes de reconocer."
        )

    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)

    # Recorte de la letra con un mínimo de 1 píxel de margen
    cropped = arr[y0 : y1 + 1, x0 : x1 + 1]
    crop_h, crop_w = cropped.shape

    # Escalar manteniendo relación de aspecto dentro de 20x20 (convención NIST/EMNIST)
    inner_box = 20
    scale = inner_box / max(crop_h, crop_w)
    new_w = max(1, int(round(crop_w * scale)))
    new_h = max(1, int(round(crop_h * scale)))

    crop_img = Image.fromarray(cropped.astype(np.uint8), mode="L")
    resized = crop_img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)

    # Colocar en lienzo 28x28 centrado geométricamente primero
    canvas_28 = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), color=0)
    paste_x = (IMAGE_SIZE - new_w) // 2
    paste_y = (IMAGE_SIZE - new_h) // 2
    canvas_28.paste(resized, (paste_x, paste_y))

    # Suavizado sutil para igualar el antialiasing de EMNIST
    canvas_28 = canvas_28.filter(ImageFilter.GaussianBlur(radius=0.35))

    result = np.asarray(canvas_28, dtype=np.float32) / 255.0
    max_after = float(result.max())
    if max_after > 0.0:
        result = np.clip(result / max_after, 0.0, 1.0)

    result = _center_by_mass(result)
    return result.astype(np.float32)


def preprocess_image_file(filepath: str | Path) -> np.ndarray:
    """Abre y valida un archivo de imagen del usuario y lo preprocesa a 28x28."""
    path = Path(filepath)
    if not path.exists() or not path.is_file():
        raise InvalidImageError(f"El archivo seleccionado no existe:\n{path}")

    try:
        with Image.open(path) as img:
            img.load()
            copy = img.copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(
            "El archivo seleccionado no es una imagen válida o está dañado.\n"
            "Formatos recomendados: PNG, JPG, JPEG, BMP."
        ) from exc

    return preprocess_pil_image(copy, auto_invert=True)


def array_to_pil_28x28(arr_28x28: np.ndarray) -> Image.Image:
    """Convierte una matriz 28x28 en [0, 1] a una imagen PIL en escala de grises."""
    clipped = np.clip(arr_28x28 * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(clipped, mode="L")


def pil_to_array_28x28(pil_image: Image.Image) -> np.ndarray:
    """Convierte una imagen PIL 28x28 en escala de grises a matriz float32 [0, 1]."""
    gray = pil_image.convert("L")
    if gray.size != (IMAGE_SIZE, IMAGE_SIZE):
        gray = gray.resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.LANCZOS)
    return (np.asarray(gray, dtype=np.float32) / 255.0).clip(0.0, 1.0)
