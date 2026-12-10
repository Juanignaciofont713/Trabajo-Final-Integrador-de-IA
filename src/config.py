"""Configuración centralizada del proyecto TFI · Letras dibujadas a mano."""

from pathlib import Path

# Directorios principales del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
FEEDBACK_DIR = BASE_DIR / "user_feedback"
FEEDBACK_IMAGES_DIR = FEEDBACK_DIR / "images"

# Archivos persistentes
FEEDBACK_JSON = FEEDBACK_DIR / "feedback.json"
RETRAIN_HISTORY_JSON = FEEDBACK_DIR / "retrain_history.json"
METRICS_JSON = MODELS_DIR / "metrics.json"

# Definición del problema: 26 letras mayúsculas (A-Z)
CLASSES = [chr(ord("A") + i) for i in range(26)]
NUM_CLASSES = len(CLASSES)
IMAGE_SIZE = 28

# Parámetros del lienzo en la interfaz gráfica (ampliados para mayor comodidad)
CANVAS_SIZE = 380
DEFAULT_BRUSH_RADIUS = 14

# Parámetros del lienzo ancho para reconocimiento de palabras completas (segmentación)
WORD_CANVAS_WIDTH = 1220
WORD_CANVAS_HEIGHT = 300
DEFAULT_WORD_BRUSH_RADIUS = 11

# Rutas de modelos entrenados y copias base (para poder restaurar tras reentrenar)
MODEL_PATHS = {
    "cnn": MODELS_DIR / "cnn_emnist.pt",
    "mlp": MODELS_DIR / "mlp_emnist.pt",
}
BASE_MODEL_PATHS = {
    "cnn": MODELS_DIR / "cnn_emnist_base.pt",
    "mlp": MODELS_DIR / "mlp_emnist_base.pt",
}
MODEL_LABELS = {
    "cnn": "Red Convolucional (CNN)",
    "mlp": "Perceptrón Multicapa (MLP)",
}


def ensure_directories() -> None:
    """Crea las carpetas de datos, modelos y feedback si aún no existen."""
    for folder in (DATA_DIR, MODELS_DIR, FEEDBACK_DIR, FEEDBACK_IMAGES_DIR):
        folder.mkdir(parents=True, exist_ok=True)
