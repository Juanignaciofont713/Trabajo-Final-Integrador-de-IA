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


def _find_connected_runs(mask: np.ndarray) -> list[dict[str, object]]:
    """Extrae componentes 8-conectados mediante barrido por segmentos horizontales (scanline).

    Es exacto a resolución completa y muy rápido (~2 ms en 960x240) usando solo NumPy.
    """
    h, w = mask.shape
    parent: list[int] = []

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Cada run es (y, x0, x1_inclusive, run_id)
    all_runs: list[tuple[int, int, int, int]] = []
    prev_row_runs: list[tuple[int, int, int]] = []  # (x0, x1, run_id)

    for y in range(h):
        row = mask[y]
        if not np.any(row):
            prev_row_runs = []
            continue
        padded = np.concatenate(([False], row, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1) - 1

        curr_row_runs: list[tuple[int, int, int]] = []
        p_idx = 0
        n_prev = len(prev_row_runs)

        for x0_np, x1_np in zip(starts, ends):
            x0, x1 = int(x0_np), int(x1_np)
            rid = len(parent)
            parent.append(rid)
            all_runs.append((y, x0, x1, rid))
            curr_row_runs.append((x0, x1, rid))

            # Conectar con runs 8-adyacentes de la fila anterior
            while p_idx < n_prev and prev_row_runs[p_idx][1] < x0 - 1:
                p_idx += 1
            j = p_idx
            while j < n_prev and prev_row_runs[j][0] <= x1 + 1:
                union(rid, prev_row_runs[j][2])
                j += 1

        prev_row_runs = curr_row_runs

    groups: dict[int, list[tuple[int, int, int]]] = {}
    for y, x0, x1, rid in all_runs:
        root = find(rid)
        groups.setdefault(root, []).append((y, x0, x1))

    components: list[dict[str, object]] = []
    for runs in groups.values():
        y0 = min(r[0] for r in runs)
        y1 = max(r[0] for r in runs)
        x0 = min(r[1] for r in runs)
        x1 = max(r[2] for r in runs)
        area = sum(r[2] - r[1] + 1 for r in runs)
        components.append(
            {
                "bbox": (x0, y0, x1, y1),
                "area": area,
                "runs": runs,
            }
        )
    return components


def _merge_overlapping_components(
    components: list[dict[str, object]],
    overlap_ratio: float = 0.35,
) -> list[dict[str, object]]:
    """Une componentes que se solapan horizontalmente (ej. barra de T/H/A o punto de i/j)."""
    merged = [
        {
            "bbox": tuple(c["bbox"]),
            "area": int(c["area"]),
            "runs": list(c["runs"]),
        }
        for c in components
    ]

    changed = True
    while changed:
        changed = False
        merged.sort(key=lambda item: item["bbox"][0])
        i = 0
        while i < len(merged):
            j = i + 1
            while j < len(merged):
                ax0, ay0, ax1, ay1 = merged[i]["bbox"]
                bx0, by0, bx1, by1 = merged[j]["bbox"]
                if bx0 > ax1:
                    break
                overlap = min(ax1, bx1) - max(ax0, bx0) + 1
                min_w = min(ax1 - ax0 + 1, bx1 - bx0 + 1)
                if overlap > 0 and (overlap / max(1, min_w)) >= overlap_ratio:
                    merged[i]["bbox"] = (min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1))
                    merged[i]["area"] = int(merged[i]["area"]) + int(merged[j]["area"])
                    merged[i]["runs"].extend(merged[j]["runs"])
                    merged.pop(j)
                    changed = True
                else:
                    j += 1
            i += 1

    merged.sort(key=lambda item: (item["bbox"][0] + item["bbox"][2]) / 2.0)
    return merged


def segment_word_pil_image(
    pil_image: Image.Image,
    auto_invert: bool = False,
) -> list[dict[str, object]]:
    """Segmenta una palabra escrita en imprenta (letras separadas) en matrices 28x28.

    Retorna una lista ordenada de izquierda a derecha donde cada elemento tiene:
        {
            "bbox": (x0, y0, x1, y1),
            "array_28x28": np.ndarray (28, 28) float32 en [0, 1],
            "space_before": bool,  # True si hay un espacio amplio respecto al carácter previo
        }
    """
    gray = pil_image.convert("L")
    arr = np.asarray(gray, dtype=np.float32)

    if auto_invert:
        border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        if float(np.median(border)) > 127.0:
            gray = ImageOps.invert(gray)
            arr = np.asarray(gray, dtype=np.float32)
        bg_level = float(np.percentile(arr, 30))
        arr = np.clip(arr - bg_level, 0.0, 255.0)
        max_val = float(arr.max())
        if max_val > 0.0:
            arr = (arr / max_val) * 255.0

    mask = arr > 20.0
    if not np.any(mask):
        raise EmptyDrawingError(
            "El lienzo de palabra está vacío. Escribí una palabra en imprenta antes de reconocer."
        )

    components = _find_connected_runs(mask)

    # Filtrar motas diminutas accidentales si existen trazos reales más grandes
    max_area = max(int(c["area"]) for c in components)
    min_keep_area = max(12, int(max_area * 0.015))
    filtered = [c for c in components if int(c["area"]) >= min_keep_area]
    if not filtered:
        filtered = components

    merged = _merge_overlapping_components(filtered, overlap_ratio=0.35)

    # Estimar ancho típico de carácter para detectar espacios entre palabras
    widths = [c["bbox"][2] - c["bbox"][0] + 1 for c in merged]
    median_w = float(np.median(widths)) if widths else 40.0
    space_threshold = max(36.0, median_w * 0.72)

    segments: list[dict[str, object]] = []
    prev_x1: int | None = None

    for comp in merged:
        x0, y0, x1, y1 = comp["bbox"]
        crop_h = y1 - y0 + 1
        crop_w = x1 - x0 + 1

        # Copiar únicamente los píxeles del componente (evita contaminación de letras vecinas inclinadas)
        isolated = np.zeros((crop_h, crop_w), dtype=np.uint8)
        for ry, rx0, rx1 in comp["runs"]:
            isolated[ry - y0, rx0 - x0 : rx1 - x0 + 1] = np.clip(
                arr[ry, rx0 : rx1 + 1], 0, 255
            ).astype(np.uint8)

        crop_pil = Image.fromarray(isolated, mode="L")
        arr_28 = preprocess_pil_image(crop_pil, auto_invert=False)

        space_before = False
        if prev_x1 is not None:
            gap = x0 - prev_x1
            if gap > space_threshold:
                space_before = True
        prev_x1 = x1

        segments.append(
            {
                "bbox": (x0, y0, x1, y1),
                "array_28x28": arr_28,
                "space_before": space_before,
            }
        )

    return segments


def segment_word_image_file(filepath: str | Path) -> tuple[Image.Image, list[dict[str, object]]]:
    """Abre un archivo de imagen con una palabra y devuelve la imagen preparada y sus segmentos."""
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

    segments = segment_word_pil_image(copy, auto_invert=True)
    return copy, segments
