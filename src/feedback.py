"""Gestión de correcciones del usuario («La red se equivocó») y reentrenamiento."""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .config import (
    BASE_MODEL_PATHS,
    CLASSES,
    DATA_DIR,
    FEEDBACK_IMAGES_DIR,
    FEEDBACK_JSON,
    MODEL_LABELS,
    MODEL_PATHS,
    RETRAIN_HISTORY_JSON,
    ensure_directories,
)
from .dataset import (
    ensure_emnist_letters_downloaded,
    get_balanced_subset,
    get_eval_transform,
    shift_emnist_label,
)
from .models import get_device, load_checkpoint, save_checkpoint
from .preprocessing import array_to_pil_28x28, pil_to_array_28x28
from torchvision import datasets


class _FeedbackReplayDataset(Dataset):
    """Combina ejemplos corregidos (con leve aumento de datos) y un buffer de EMNIST."""

    def __init__(
        self,
        feedback_images: list[np.ndarray],
        feedback_labels: list[int],
        replay_subset: Dataset,
        feedback_repeats: int,
    ) -> None:
        self.feedback_images = feedback_images
        self.feedback_labels = feedback_labels
        self.replay_subset = replay_subset
        self.feedback_repeats = feedback_repeats
        self.n_feedback_total = len(feedback_images) * feedback_repeats

    def __len__(self) -> int:
        return self.n_feedback_total + len(self.replay_subset)

    def _augment_feedback(self, arr: np.ndarray, idx: int) -> np.ndarray:
        # Mantener la primera copia exacta de cada dibujo y perturbar levemente las repeticiones
        if idx < len(self.feedback_images):
            return arr.copy()

        shifted = np.zeros_like(arr)
        dy = int(np.random.randint(-1, 2))
        dx = int(np.random.randint(-1, 2))
        h, w = arr.shape

        src_y0, src_y1 = max(0, -dy), min(h, h - dy)
        src_x0, src_x1 = max(0, -dx), min(w, w - dx)
        dst_y0 = max(0, dy)
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        dst_x0 = max(0, dx)
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]

        scale = float(np.random.uniform(0.90, 1.08))
        return np.clip(shifted * scale, 0.0, 1.0).astype(np.float32)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if idx < self.n_feedback_total:
            fb_idx = idx % len(self.feedback_images)
            arr = self._augment_feedback(self.feedback_images[fb_idx], idx)
            tensor = torch.from_numpy(arr).unsqueeze(0)
            return tensor, self.feedback_labels[fb_idx]

        replay_idx = idx - self.n_feedback_total
        img, label = self.replay_subset[replay_idx]
        return img, int(label)


def load_corrections() -> list[dict[str, Any]]:
    """Lee el listado de correcciones guardadas cuya imagen existe en disco."""
    ensure_directories()
    if not FEEDBACK_JSON.exists():
        return []
    try:
        raw = json.loads(FEEDBACK_JSON.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    valid_records = []
    for item in raw:
        img_path = Path(item.get("image_path", ""))
        if not img_path.is_absolute():
            img_path = FEEDBACK_IMAGES_DIR / img_path.name
        if img_path.exists() and item.get("true_letter") in CLASSES:
            record = dict(item)
            record["resolved_image_path"] = str(img_path)
            valid_records.append(record)
    return valid_records


def get_feedback_count() -> int:
    """Devuelve la cantidad de correcciones válidas guardadas."""
    return len(load_corrections())


def save_correction(
    arr_28x28: np.ndarray,
    predicted_letter: str,
    true_letter: str,
    confidence: float,
    model_type: str,
) -> dict[str, Any]:
    """Guarda el dibujo 28x28 junto con la letra correcta indicada por el usuario."""
    ensure_directories()
    true_letter = true_letter.strip().upper()
    if true_letter not in CLASSES:
        raise ValueError(f"Letra inválida: {true_letter!r}. Debe estar entre A y Z.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"corr_{timestamp}_{true_letter}.png"
    img_path = FEEDBACK_IMAGES_DIR / filename
    array_to_pil_28x28(arr_28x28).save(img_path)

    existing: list[dict[str, Any]] = []
    if FEEDBACK_JSON.exists():
        try:
            existing = json.loads(FEEDBACK_JSON.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = []

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "image_file": filename,
        "image_path": str(img_path),
        "predicted_letter": predicted_letter,
        "true_letter": true_letter,
        "confidence": round(float(confidence), 4),
        "model_type": model_type,
    }
    existing.append(record)
    FEEDBACK_JSON.write_text(
        json.dumps(existing, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return record


def restore_base_model(model_type: str) -> bool:
    """Restaura los pesos originales previos a cualquier reentrenamiento con feedback."""
    base_path = BASE_MODEL_PATHS[model_type]
    target_path = MODEL_PATHS[model_type]
    if not base_path.exists():
        return False
    shutil.copy2(base_path, target_path)
    return True


@torch.no_grad()
def _evaluate_feedback_examples(
    model: nn.Module,
    images: list[np.ndarray],
    labels: list[int],
    device: torch.device,
) -> dict[str, Any]:
    """Mide aciertos y confianza promedio sobre los dibujos corregidos del usuario."""
    model.eval()
    batch = torch.stack([torch.from_numpy(img).unsqueeze(0) for img in images]).to(device)
    logits = model(batch)
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)

    correct = sum(int(pred == true_y) for pred, true_y in zip(preds, labels))
    true_confs = [float(probs[i, true_y]) for i, true_y in enumerate(labels)]
    total = len(labels)
    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / max(1, total),
        "avg_true_confidence": float(np.mean(true_confs)) if true_confs else 0.0,
    }


@torch.no_grad()
def _evaluate_emnist_subset(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Mide precisión en un subconjunto de prueba EMNIST para verificar no-olvido."""
    model.eval()
    correct = 0
    total = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        preds = model(imgs).argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += labels.size(0)
    return correct / max(1, total)


def retrain_with_feedback(
    model_type: str,
    epochs: int = 6,
    lr: float = 5e-4,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Reentrena (fine-tuning) el modelo elegido con las correcciones y mide la mejora.

    Para evitar el olvido catastrófico, mezcla los dibujos corregidos del usuario
    con un pequeño buffer de repetición (replay) de EMNIST Letters y evalúa antes
    y después tanto sobre las correcciones como sobre un conjunto de prueba EMNIST.
    """
    ensure_directories()
    records = load_corrections()
    if not records:
        raise ValueError(
            "Todavía no hay ejemplos corregidos guardados.\n"
            "Primero dibujá una letra, presioná «Reconocer» y usá «La red se equivocó»."
        )

    def notify(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)

    model_path = MODEL_PATHS[model_type]
    base_path = BASE_MODEL_PATHS[model_type]
    if model_path.exists() and not base_path.exists():
        shutil.copy2(model_path, base_path)

    device = get_device()
    notify(f"Cargando modelo {model_type.upper()} en {device}...")
    model, metadata = load_checkpoint(model_type, model_path, device=device)

    feedback_images: list[np.ndarray] = []
    feedback_labels: list[int] = []
    for rec in records:
        with Image.open(rec["resolved_image_path"]) as img:
            arr = pil_to_array_28x28(img)
        feedback_images.append(arr)
        feedback_labels.append(CLASSES.index(rec["true_letter"]))

    notify("Preparando subconjunto de control EMNIST Letters...")
    ensure_emnist_letters_downloaded()
    eval_transform = get_eval_transform()
    emnist_train = datasets.EMNIST(
        root=str(DATA_DIR),
        split="letters",
        train=True,
        download=False,
        transform=eval_transform,
        target_transform=shift_emnist_label,
    )
    emnist_test = datasets.EMNIST(
        root=str(DATA_DIR),
        split="letters",
        train=False,
        download=False,
        transform=eval_transform,
        target_transform=shift_emnist_label,
    )

    # 40 muestras por clase = 1,040 muestras balanceadas (rápido y representativo)
    replay_subset = get_balanced_subset(emnist_train, per_class=40, seed=123)
    val_subset = get_balanced_subset(emnist_test, per_class=40, seed=456)
    val_loader = DataLoader(val_subset, batch_size=128, shuffle=False, num_workers=0)

    notify("Midiendo rendimiento ANTES del reentrenamiento...")
    before_fb = _evaluate_feedback_examples(model, feedback_images, feedback_labels, device)
    before_emnist_acc = _evaluate_emnist_subset(model, val_loader, device)

    # Balancear repeticiones de feedback (~350 ejemplos de usuario frente a 1040 de replay)
    target_fb_samples = max(260, len(feedback_images) * 12)
    repeats = max(1, target_fb_samples // len(feedback_images))
    mixed_ds = _FeedbackReplayDataset(
        feedback_images=feedback_images,
        feedback_labels=feedback_labels,
        replay_subset=replay_subset,
        feedback_repeats=repeats,
    )
    mixed_loader = DataLoader(mixed_ds, batch_size=64, shuffle=True, num_workers=0)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    start_time = time.perf_counter()
    for epoch in range(1, epochs + 1):
        notify(f"Reentrenando {model_type.upper()} · época {epoch}/{epochs}...")
        model.train()
        for imgs, labels in mixed_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()

    elapsed = round(time.perf_counter() - start_time, 1)

    notify("Midiendo rendimiento DESPUÉS del reentrenamiento...")
    after_fb = _evaluate_feedback_examples(model, feedback_images, feedback_labels, device)
    after_emnist_acc = _evaluate_emnist_subset(model, val_loader, device)

    updated_meta = dict(metadata)
    updated_meta["retrained_at"] = datetime.now().isoformat(timespec="seconds")
    updated_meta["retrain_runs"] = int(updated_meta.get("retrain_runs", 0)) + 1
    updated_meta["feedback_samples_used"] = len(feedback_images)
    save_checkpoint(model, model_type, model_path, metadata=updated_meta)

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_type": model_type,
        "model_label": MODEL_LABELS[model_type],
        "feedback_count": len(feedback_images),
        "epochs": epochs,
        "elapsed_sec": elapsed,
        "before_feedback": before_fb,
        "after_feedback": after_fb,
        "before_emnist_acc": round(before_emnist_acc, 4),
        "after_emnist_acc": round(after_emnist_acc, 4),
    }

    history: list[dict[str, Any]] = []
    if RETRAIN_HISTORY_JSON.exists():
        try:
            history = json.loads(RETRAIN_HISTORY_JSON.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            history = []
    history.append(report)
    RETRAIN_HISTORY_JSON.write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    notify("Reentrenamiento completado.")
    return report
