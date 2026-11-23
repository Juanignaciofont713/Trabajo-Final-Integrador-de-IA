"""Arquitecturas de redes neuronales (MLP y CNN) y utilidades de inferencia."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .config import CLASSES, NUM_CLASSES


class LetterMLP(nn.Module):
    """Perceptrón Multicapa (MLP) para clasificar letras 28x28 en 26 clases (A-Z).

    Aplana los 784 píxeles de entrada y aplica tres capas ocultas densas con
    BatchNorm, activación ReLU y Dropout para reducir sobreajuste.
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LetterCNN(nn.Module):
    """Red Neuronal Convolucional (CNN) para clasificar letras 28x28 en 26 clases.

    Preserva la estructura espacial 2D mediante dos bloques convolucionales
    (32 y 64 filtros) con MaxPooling, seguidos de un clasificador denso.
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Bloque 1: 1x28x28 -> 32x14x14
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(0.15),
            # Bloque 2: 32x14x14 -> 64x7x7
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(0.20),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def get_device() -> torch.device:
    """Devuelve GPU CUDA si está disponible; de lo contrario CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_model(model_type: str) -> nn.Module:
    """Instancia la arquitectura solicitada ('mlp' o 'cnn')."""
    model_type = model_type.lower()
    if model_type == "mlp":
        return LetterMLP()
    if model_type == "cnn":
        return LetterCNN()
    raise ValueError(f"Tipo de modelo no soportado: {model_type!r}. Use 'mlp' o 'cnn'.")


def count_parameters(model: nn.Module) -> int:
    """Cuenta los parámetros entrenables de una red."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(
    model: nn.Module,
    model_type: str,
    path: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Guarda los pesos y metadatos de un modelo en formato PyTorch (.pt)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": model_type.lower(),
        "state_dict": model.state_dict(),
        "classes": CLASSES,
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_checkpoint(
    model_type: str,
    path: Path,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Carga un modelo entrenado desde disco en modo evaluación."""
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en:\n{path}\n\n"
            "Ejecutá primero 'python -m src.train' para entrenar y guardar los modelos."
        )
    target_device = device or get_device()
    checkpoint = torch.load(path, map_location=target_device, weights_only=False)
    resolved_type = checkpoint.get("model_type", model_type)
    model = create_model(resolved_type).to(target_device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    metadata = checkpoint.get("metadata", {})
    return model, metadata


@torch.no_grad()
def predict_array(
    model: nn.Module,
    arr_28x28: np.ndarray,
    device: torch.device,
    top_k: int = 3,
) -> tuple[str, float, list[tuple[str, float]]]:
    """Ejecuta inferencia sobre una imagen 28x28 normalizada en [0, 1].

    Retorna:
        (letra_ganadora, confianza_ganadora, lista_top_k[(letra, probabilidad)])
    """
    model.eval()
    tensor = torch.from_numpy(arr_28x28.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    top_indices = np.argsort(probs)[::-1][:top_k]
    top_predictions = [(CLASSES[int(idx)], float(probs[int(idx)])) for idx in top_indices]
    best_letter, best_conf = top_predictions[0]
    return best_letter, best_conf, top_predictions
