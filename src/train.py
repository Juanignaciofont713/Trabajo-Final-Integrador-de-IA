"""Entrenamiento y evaluación comparativa de MLP y CNN sobre EMNIST Letters."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import (
    BASE_MODEL_PATHS,
    CLASSES,
    METRICS_JSON,
    MODEL_LABELS,
    MODEL_PATHS,
    NUM_CLASSES,
    ensure_directories,
)
from .dataset import get_dataloaders
from .models import count_parameters, create_model, get_device, save_checkpoint


def set_seed(seed: int = 42) -> None:
    """Fija semillas para reproducibilidad de experimentos."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Evalúa pérdida promedio, precisión global y precisión por letra."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    correct_total = 0

    class_correct = np.zeros(NUM_CLASSES, dtype=np.int64)
    class_total = np.zeros(NUM_CLASSES, dtype=np.int64)

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        preds = logits.argmax(dim=1)
        correct_mask = preds == labels
        correct_total += int(correct_mask.sum().item())

        for cls_idx in range(NUM_CLASSES):
            cls_mask = labels == cls_idx
            cls_count = int(cls_mask.sum().item())
            if cls_count > 0:
                class_total[cls_idx] += cls_count
                class_correct[cls_idx] += int((correct_mask & cls_mask).sum().item())

    per_class_acc = {
        CLASSES[i]: round(float(class_correct[i] / max(1, class_total[i])), 4)
        for i in range(NUM_CLASSES)
    }
    return {
        "loss": round(total_loss / max(1, total_samples), 4),
        "accuracy": round(correct_total / max(1, total_samples), 4),
        "correct": correct_total,
        "total": total_samples,
        "per_class_accuracy": per_class_acc,
    }


def train_single_model(
    model_type: str,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    """Entrena un modelo ('mlp' o 'cnn'), guarda el mejor checkpoint y devuelve métricas."""
    print(f"\n{'=' * 65}")
    print(f"Entrenando {MODEL_LABELS[model_type]} ({model_type.upper()}) en {device}")
    print(f"{'=' * 65}")

    model = create_model(model_type).to(device)
    num_params = count_parameters(model)
    print(f"Parámetros entrenables: {num_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.04)
    eval_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = -1.0
    best_eval: dict[str, Any] = {}
    history: list[dict[str, float]] = []
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        train_correct = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            running_loss += float(loss.item()) * batch_size
            seen += batch_size
            train_correct += int((logits.argmax(dim=1) == labels).sum().item())

        scheduler.step()

        train_loss = running_loss / max(1, seen)
        train_acc = train_correct / max(1, seen)
        eval_stats = evaluate_model(model, test_loader, eval_criterion, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_accuracy": round(train_acc, 4),
                "test_loss": eval_stats["loss"],
                "test_accuracy": eval_stats["accuracy"],
            }
        )

        marker = ""
        if eval_stats["accuracy"] > best_acc:
            best_acc = eval_stats["accuracy"]
            best_eval = eval_stats
            metadata = {
                "model_type": model_type,
                "model_label": MODEL_LABELS[model_type],
                "test_accuracy": best_acc,
                "test_loss": eval_stats["loss"],
                "epochs": epochs,
                "best_epoch": epoch,
                "num_params": num_params,
                "trained_at": datetime.now().isoformat(timespec="seconds"),
            }
            save_checkpoint(model, model_type, MODEL_PATHS[model_type], metadata=metadata)
            shutil.copy2(MODEL_PATHS[model_type], BASE_MODEL_PATHS[model_type])
            marker = "  <-- mejor modelo guardado"

        print(
            f"Época {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc * 100:5.2f}% | "
            f"Test Loss: {eval_stats['loss']:.4f} Acc: {eval_stats['accuracy'] * 100:5.2f}%{marker}"
        )

    elapsed = round(time.perf_counter() - start_time, 1)
    sorted_classes = sorted(best_eval["per_class_accuracy"].items(), key=lambda kv: kv[1])

    summary = {
        "model_type": model_type,
        "label": MODEL_LABELS[model_type],
        "num_params": num_params,
        "epochs": epochs,
        "train_time_sec": elapsed,
        "best_test_accuracy": best_acc,
        "best_test_loss": best_eval["loss"],
        "test_samples": best_eval["total"],
        "hardest_letters": sorted_classes[:5],
        "easiest_letters": list(reversed(sorted_classes[-5:])),
        "history": history,
    }
    print(
        f"--> Finalizado {model_type.upper()} en {elapsed}s | "
        f"Mejor Test Accuracy: {best_acc * 100:.2f}%"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrena modelos MLP y CNN sobre EMNIST Letters (26 clases A-Z)."
    )
    parser.add_argument(
        "--model",
        choices=("all", "mlp", "cnn"),
        default="all",
        help="Arquitectura a entrenar (por defecto: all).",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Cantidad de épocas.")
    parser.add_argument("--batch-size", type=int, default=128, help="Tamaño de lote.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Tasa de aprendizaje inicial.")
    parser.add_argument(
        "--synthetic-per-class",
        type=int,
        default=600,
        help="Muestras sintéticas en mayúsculas A-Z por clase para reforzar trazos imprenta.",
    )
    args = parser.parse_args()

    ensure_directories()
    set_seed(42)
    device = get_device()
    print(f"Dispositivo detectado: {device}")

    train_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        download=True,
        use_uppercase_boost=args.synthetic_per_class > 0,
        synthetic_per_class=args.synthetic_per_class,
    )
    print(
        f"Base de conocimiento cargada: "
        f"{len(train_loader.dataset):,} entrenamiento (EMNIST + refuerzo mayúsculas) | "
        f"{len(test_loader.dataset):,} prueba EMNIST oficial"
    )

    metrics: dict[str, Any] = {}
    if METRICS_JSON.exists():
        try:
            metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metrics = {}

    models_to_train = ["mlp", "cnn"] if args.model == "all" else [args.model]
    for model_type in models_to_train:
        metrics[model_type] = train_single_model(
            model_type=model_type,
            train_loader=train_loader,
            test_loader=test_loader,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
        )

    metrics["updated_at"] = datetime.now().isoformat(timespec="seconds")
    METRICS_JSON.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nMétricas guardadas en: {METRICS_JSON}")
    if "mlp" in metrics and "cnn" in metrics:
        mlp_acc = metrics["mlp"]["best_test_accuracy"] * 100
        cnn_acc = metrics["cnn"]["best_test_accuracy"] * 100
        diff = cnn_acc - mlp_acc
        print("\n=== Comparativa MLP vs CNN (EMNIST Letters Test) ===")
        print(f"  MLP: {mlp_acc:.2f}% ({metrics['mlp']['num_params']:,} parámetros)")
        print(f"  CNN: {cnn_acc:.2f}% ({metrics['cnn']['num_params']:,} parámetros)")
        print(f"  Diferencia CNN sobre MLP: {diff:+.2f} puntos porcentuales")


if __name__ == "__main__":
    main()
