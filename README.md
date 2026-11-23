# Trabajo Final Integrador · Reconocedor de Letras Manuscritas (A–Z)

**Materia:** Inteligencia Artificial · Universidad del Norte Santo Tomás de Aquino  
**Variante 1:** Letras dibujadas a mano con interfaz gráfica (26 clases, dataset **EMNIST Letters**)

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

Evaluación sobre el conjunto de prueba oficial de **EMNIST Letters** (**20.800** imágenes, 26 clases `A–Z`), entrenados durante 12 épocas con aumento de datos afín suave y `AdamW` + `CosineAnnealingLR`:

| Modelo | Parámetros | Test Accuracy | Test Loss | Letras más fáciles | Letras más difíciles |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Perceptrón Multicapa (MLP)** | 571.290 | **93,35%** | 0,1989 | Z (98%), M (98%), T (98%), P (98%), S (98%) | I (73%), L (78%), G (79%), Q (87%), J (92%) |
| **Red Convolucional (CNN)** | 875.642 | **95,32%** | 0,1379 | M (99,6%), Z (99,5%), P (99,1%), W (98,8%), S (98,8%) | L (75%), I (78%), G (86%), Q (91%), V (95%) |

**Conclusión:** La **CNN** supera al **MLP** en **+1,97 puntos porcentuales** (reduciendo el error relativo en casi un 30%, de `6,65%` a `4,68%`) porque las convoluciones 2D extraen patrones espaciales locales invariantes a pequeños desplazamientos del trazo. Además, la mayor fuente de confusión en EMNIST Letters ocurre entre `I` y `L` (dado que EMNIST agrupa mayúsculas y minúsculas en la misma clase, y una `l` minúscula manuscrita es visualmente idéntica a una `I` mayúscula sin serifas).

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
