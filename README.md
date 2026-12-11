# Trabajo Final Integrador · Reconocedor de Letras Manuscritas (A–Z)

**Materia:** Inteligencia Artificial · Universidad del Norte Santo Tomás de Aquino  
**Integrantes:** Juan Ignacio Font · Miguel Gerónimo Font  
**Variante 1:** Letras dibujadas a mano con interfaz gráfica (26 clases, dataset **EMNIST Letters** + segmentación de palabras completas)

---

## 1. Objetivo y funcionalidades implementadas

Esta aplicación de escritorio permite reconocer letras mayúsculas (`A–Z`) dibujadas con el mouse (o cargadas desde un archivo de imagen) mediante redes neuronales entrenadas en PyTorch sobre **EMNIST Letters** (`28×28` píxeles).

### Requisitos cumplidos
- **Interfaz gráfica en Tkinter** (sin uso por consola para el usuario final).
- **Lienzo de dibujo 280×280** con grosor ajustable, botones **Reconocer** y **Borrar**, más atajos de teclado (`Enter` y `Esc`/`Supr`).
- **Carga de imagen desde archivo** (PNG, JPG, BMP) con inversión automática si el fondo es claro, y **Ejemplos reales del conjunto de prueba EMNIST**.
- **Manejo claro de errores sin cierre inesperado**: lienzo vacío, archivos inválidos o corruptos, imágenes sin trazos o intentos de reentrenamiento sin correcciones guardadas.
- **Resultado completo**: letra reconocida, porcentaje de confianza y **Top 3 letras más probables** con barras visuales.
- **Vista real de entrada (28×28)**: muestra la imagen exacta (recortada, centrada por centro de masa y escalada a `28×28`) tal como ingresa a la red neuronal.
- **Modo Palabra**: permite dibujar varias letras seguidas para armar palabras completas (con agregado automático opcional, espacio, borrar última letra, limpiar y copiar).
- **Reconocimiento de Palabra Completa por Segmentación (pestaña dedicada)**: lienzo ancho (`960×210`) que permite escribir una palabra entera en imprenta, segmenta cada carácter mediante componentes 8-conectados con fusión de trazos solapados horizontalmente (`H`, `T`, `A`, `i`), detecta espacios entre palabras, dibuja recuadros sobre el lienzo y muestra cada `28×28` reconocido con la misma red `CNN`/`MLP` sin reentrenar.
- **Comparativa MLP vs. CNN**: se entrenan y guardan ambas arquitecturas (**Perceptrón Multicapa** y **Red Convolucional**) y el usuario puede alternar entre ellas en vivo y ver su comparativa de métricas.
- **Extra «Para ir más allá»**:
  - Botón **«La red se equivocó»**: guarda el dibujo `28×28` junto con la letra correcta elegida por el usuario en `user_feedback/`.
  - Botón **«Reentrenar y medir mejora»**: aplica *fine-tuning* controlado combinando los ejemplos corregidos con un *replay buffer* de EMNIST (para evitar olvido catastrófico) y reporta la comparativa **Antes vs. Después** tanto en los dibujos del usuario como en el conjunto de prueba EMNIST.

---

## 2. Estructura del proyecto

```text
tfi-letras-emnist/
├── main.py                  # Punto de entrada de la interfaz gráfica
├── requirements.txt         # Dependencias del proyecto
├── README.md                # Documentación de instalación, uso y defensa
├── src/
│   ├── config.py            # Rutas, constantes y clases A–Z
│   ├── dataset.py           # Carga de EMNIST Letters (corrección de orientación y etiquetas 0..25)
│   ├── preprocessing.py     # Pipeline de conversión a 28×28 (recorte, 20×20, centrado por masa)
│   ├── models.py            # Definición de LetterMLP y LetterCNN + inferencia Top-3
│   ├── train.py             # Entrenamiento, evaluación y comparativa MLP vs. CNN
│   ├── feedback.py          # Guardado de correcciones y reentrenamiento con medición Antes/Después
│   └── app.py               # Aplicación de escritorio en Tkinter
├── models/                  # Modelos entrenados (.pt) y métricas (metrics.json)
├── data/                    # Dataset EMNIST descargado automáticamente
└── user_feedback/           # Ejemplos corregidos e historial de reentrenamientos
```

---

## 3. Instalación y ejecución

> Requisitos: **Python 3.12** (con Tkinter incluido en la instalación estándar de Python para Windows).

### 1) Crear y activar entorno virtual
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Instalar dependencias
Con GPU NVIDIA (CUDA 12.4):
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install pillow numpy
```
O solo con CPU:
```powershell
pip install -r requirements.txt
```

### 3) Entrenar los modelos (opcional si ya existen los archivos `.pt` en `models/`)
```powershell
python -m src.train
```
Este comando descarga automáticamente **EMNIST Letters** (~124.800 imágenes de entrenamiento y 20.800 de prueba), entrena tanto **MLP** como **CNN**, guarda los mejores pesos en `models/` y genera `models/metrics.json`.

### 4) Ejecutar la aplicación gráfica
```powershell
python main.py
```
O simplemente haciendo doble clic en `ejecutar_app.bat` en Windows.

---

## 4. Resultados experimentales (MLP vs. CNN)

Evaluación sobre el conjunto de prueba oficial de **EMNIST Letters** (**20.800** imágenes, 26 clases `A–Z`), entrenados durante **15 épocas** sobre una base ampliada de **140.400 muestras** (`124.800` EMNIST Letters + `15.600` muestras de refuerzo en mayúsculas `A–Z` con 24 tipografías) con `label_smoothing=0.04`, aumento afín enriquecido, `AdamW`, `CosineAnnealingLR` y **Test-Time Augmentation (TTA de 5 vistas)** en inferencia:

| Modelo | Parámetros | Test Accuracy | Test Loss | Peso en disco |
| :--- | :---: | :---: | :---: | :---: |
| **Perceptrón Multicapa (MLP)** | 571.290 | **93,30%** | 0,2100 | 2,19 MB |
| **Red Convolucional (CNN · 3 bloques)** | 1.084.922 | **95,57%** | 0,1472 | 4,16 MB |

**Conclusión:** La **CNN de 3 bloques** (`32 → 64 → 128` + `AdaptiveAvgPool2d`) supera al **MLP** en **+2,27 puntos porcentuales** (reduciendo el error relativo en más de un 33%, de `6,70%` a `4,43%`) y ofrece una gran robustez sobre letras mayúsculas dibujadas con el mouse y palabras completas segmentadas.

---

## 5. Puntos clave para explicar en la defensa en vivo

1. **Preprocesamiento de EMNIST Letters (`src/dataset.py`)**:
   - Las imágenes crudas de EMNIST vienen transpuestas (formato MATLAB), por lo que se aplica la transpuesta (`Image.Transpose.TRANSPOSE`) para dejar las letras derechas.
   - Las etiquetas originales van de `1` a `26`, por lo que se resta `1` para obtener índices `0..25` compatibles con `CrossEntropyLoss` en PyTorch.
2. **Preprocesamiento del dibujo del mouse (`src/preprocessing.py`)**:
   - Se recorta la letra a su caja delimitadora (*bounding box*), se escala proporcionalmente dentro de `20×20` píxeles (dejando margen de `4` px como en NIST/EMNIST), se aplica un suavizado ligero y se centra usando su **centro de masa** dentro del lienzo `28×28`.
   - Esa misma imagen `28×28` normalizada en `[0, 1]` es la que se muestra en la vista previa y entra a la red.
3. **Diferencia entre MLP y CNN (`src/models.py`)**:
   - **MLP (`LetterMLP`)**: aplana la imagen en un vector de `784` valores y pasa por capas densas (`784 → 512 → 256 → 128 → 26`) con `BatchNorm`, `ReLU` y `Dropout`. Pierde noción explícita de vecindad espacial 2D.
   - **CNN (`LetterCNN`)**: usa convoluciones 2D (`3×3`) con `MaxPool2d` para detectar bordes, curvas y trazos sin importar pequeños desplazamientos, logrando mayor precisión y mejor tolerancia a dibujos manuales.
4. **Salida probabilística (`Softmax` y Top-3)**:
   - La red devuelve 26 *logits* crudos; `softmax` los convierte en probabilidades que suman `100%`, permitiendo mostrar la confianza de la clase ganadora y las 3 letras más probables.
5. **Reentrenamiento con feedback (`src/feedback.py`)**:
   - Para que la red aprenda de los dibujos corregidos sin olvidar el resto del alfabeto (*catastrophic forgetting*), se realiza un *fine-tuning* con tasa de aprendizaje baja (`5e-4`) mezclando los ejemplos corregidos con un *replay buffer* balanceado de EMNIST Letters, midiendo la precisión **Antes y Después** tanto sobre las correcciones como sobre un subconjunto de prueba EMNIST.
