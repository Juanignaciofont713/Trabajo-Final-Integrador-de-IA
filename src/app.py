"""Interfaz gráfica en Tkinter para reconocimiento de letras manuscritas (EMNIST Letters)."""

from __future__ import annotations

import json
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from .config import (
    CANVAS_SIZE,
    CLASSES,
    DEFAULT_BRUSH_RADIUS,
    DEFAULT_WORD_BRUSH_RADIUS,
    IMAGE_SIZE,
    METRICS_JSON,
    MODEL_LABELS,
    MODEL_PATHS,
    WORD_CANVAS_HEIGHT,
    WORD_CANVAS_WIDTH,
    ensure_directories,
)
from .dataset import get_random_test_sample
from .feedback import (
    get_feedback_count,
    restore_base_model,
    retrain_with_feedback,
    save_correction,
)
from .models import get_device, load_checkpoint, predict_array, predict_word_segments
from .preprocessing import (
    EmptyDrawingError,
    InvalidImageError,
    array_to_pil_28x28,
    preprocess_image_file,
    preprocess_pil_image,
    segment_word_image_file,
    segment_word_pil_image,
)

# Paleta de colores limpia y legible
BG_MAIN = "#F1F5F9"
BG_CARD = "#FFFFFF"
BG_HEADER = "#0F172A"
BORDER_COLOR = "#CBD5E1"
TEXT_PRIMARY = "#0F172A"
TEXT_MUTED = "#475569"
ACCENT_BLUE = "#2563EB"
ACCENT_BLUE_DARK = "#1D4ED8"
ACCENT_GREEN = "#059669"
ACCENT_RED = "#DC2626"
ACCENT_AMBER = "#D97706"


class LetterRecognizerApp(tk.Tk):
    """Aplicación de escritorio para reconocer letras dibujadas con el mouse."""

    def __init__(self) -> None:
        super().__init__()
        ensure_directories()

        self.title("TFI Inteligencia Artificial · Reconocedor de Letras y Palabras (A–Z)")
        self.geometry("1320x950")
        self.minsize(1260, 880)
        self.configure(bg=BG_MAIN)

        self.device = get_device()
        self.models: dict[str, Any] = {}
        self.model_meta: dict[str, dict[str, Any]] = {}
        self.metrics_data: dict[str, Any] = self._load_metrics_json()

        # Estado del lienzo y la última predicción
        self.brush_radius = tk.IntVar(value=DEFAULT_BRUSH_RADIUS)
        self.selected_model = tk.StringVar(value="cnn")
        self.word_mode = tk.BooleanVar(value=False)
        self.auto_clear_word = tk.BooleanVar(value=True)
        self.word_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Listo. Dibujá una letra mayúscula y presioná Reconocer.")

        self.pil_canvas = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.pil_draw = ImageDraw.Draw(self.pil_canvas)
        self._last_xy: tuple[int, int] | None = None
        self._canvas_bg_photo: ImageTk.PhotoImage | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None

        self.last_arr_28x28: np.ndarray | None = None
        self.last_pred_letter: str | None = None
        self.last_pred_conf: float = 0.0
        self.last_top3: list[tuple[str, float]] = []
        self._is_retraining = False

        # Estado de la pestaña 2: Reconocer Palabra Completa (segmentación)
        self.word_brush_radius = tk.IntVar(value=DEFAULT_WORD_BRUSH_RADIUS)
        self.full_word_result_var = tk.StringVar(value="")
        self.full_word_meta_var = tk.StringVar(value="Escribí una palabra en imprenta y presioná Reconocer palabra.")
        self.pil_word_canvas = Image.new("L", (WORD_CANVAS_WIDTH, WORD_CANVAS_HEIGHT), color=0)
        self.pil_word_draw = ImageDraw.Draw(self.pil_word_canvas)
        self._word_last_xy: tuple[int, int] | None = None
        self._word_bg_photo: ImageTk.PhotoImage | None = None
        self._seg_preview_photos: list[ImageTk.PhotoImage] = []
        self.last_word_segments: list[dict[str, Any]] | None = None
        self.last_word_chars: list[dict[str, Any]] = []

        self._configure_styles()
        self._load_available_models()
        self._build_ui()
        self._bind_shortcuts()
        self._refresh_feedback_counter()
        self._render_empty_preview()

        # Asegurar visibilidad y traer la ventana al frente al iniciar en Windows
        self.deiconify()
        self.state("normal")
        self.lift()
        self.attributes("-topmost", True)
        self.after(400, lambda: self.attributes("-topmost", False))
        self.focus_force()

        if not self.models:
            self.after(
                250,
                lambda: messagebox.showwarning(
                    "Modelos no encontrados",
                    "Todavía no se encontraron modelos entrenados en la carpeta 'models/'.\n\n"
                    "Ejecutá primero desde la terminal:\n"
                    "    python -m src.train\n\n"
                    "Luego volvé a abrir esta aplicación.",
                ),
            )

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TFrame", background=BG_MAIN)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure("TCheckbutton", background=BG_CARD, foreground=TEXT_PRIMARY, font=("Segoe UI", 10))
        style.configure("TRadiobutton", background=BG_HEADER, foreground="#F8FAFC", font=("Segoe UI", 10, "bold"))
        style.configure("TNotebook", background=BG_MAIN, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background="#E2E8F0",
            foreground=TEXT_MUTED,
            padding=(16, 7),
            font=("Segoe UI", 10, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", BG_CARD)],
            foreground=[("selected", ACCENT_BLUE_DARK)],
        )

    def _load_metrics_json(self) -> dict[str, Any]:
        if not METRICS_JSON.exists():
            return {}
        try:
            return json.loads(METRICS_JSON.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _load_available_models(self) -> None:
        self.models.clear()
        self.model_meta.clear()
        for key in ("cnn", "mlp"):
            path = MODEL_PATHS[key]
            if path.exists():
                try:
                    model, meta = load_checkpoint(key, path, device=self.device)
                    self.models[key] = model
                    self.model_meta[key] = meta
                except Exception as exc:
                    messagebox.showerror(
                        "Error al cargar modelo",
                        f"No se pudo cargar el modelo {key.upper()}:\n{exc}",
                    )

        if "cnn" in self.models:
            self.selected_model.set("cnn")
        elif "mlp" in self.models:
            self.selected_model.set("mlp")

    # ------------------------------------------------------------------
    # Construcción de la interfaz
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self._build_header()

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=14, pady=(8, 6))

        # Pestaña 1: Reconocimiento de letra individual + Modo Palabra secuencial
        self.tab_letter = tk.Frame(self.notebook, bg=BG_MAIN)
        self.notebook.add(self.tab_letter, text="  Reconocer Letra (A–Z)  ")

        main_container = tk.Frame(self.tab_letter, bg=BG_MAIN)
        main_container.pack(fill="both", expand=True, padx=4, pady=(10, 8))
        main_container.columnconfigure(0, weight=0)
        main_container.columnconfigure(1, weight=1)
        main_container.rowconfigure(0, weight=1)

        self._build_left_panel(main_container)
        self._build_right_panel(main_container)
        self._build_word_panel(self.tab_letter)

        # Pestaña 2: Reconocimiento de palabra completa mediante segmentación
        self.tab_full_word = tk.Frame(self.notebook, bg=BG_MAIN)
        self.notebook.add(self.tab_full_word, text="  Reconocer Palabra Completa (Segmentación)  ")
        self._build_full_word_tab(self.tab_full_word)

        self._build_status_bar()

    def _build_header(self) -> None:
        header = tk.Frame(self, bg=BG_HEADER, height=62)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        left = tk.Frame(header, bg=BG_HEADER)
        left.pack(side="left", padx=18, pady=8)

        tk.Label(
            left,
            text="Reconocedor de Letras Manuscritas (A–Z)",
            bg=BG_HEADER,
            fg="#FFFFFF",
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left,
            text="TFI Inteligencia Artificial · Dataset EMNIST Letters (28×28)",
            bg=BG_HEADER,
            fg="#94A3B8",
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        right = tk.Frame(header, bg=BG_HEADER)
        right.pack(side="right", padx=16)

        tk.Label(
            right,
            text="Modelo activo:",
            bg=BG_HEADER,
            fg="#CBD5E1",
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 8))

        for key in ("cnn", "mlp"):
            acc_str = self._format_model_acc_short(key)
            label_text = f"{key.upper()} {acc_str}".strip()
            rb = tk.Radiobutton(
                right,
                text=label_text,
                variable=self.selected_model,
                value=key,
                command=self._on_model_changed,
                bg=BG_HEADER,
                fg="#FFFFFF",
                activebackground=BG_HEADER,
                activeforeground="#FFFFFF",
                selectcolor="#1E40AF",
                font=("Segoe UI", 9, "bold"),
                indicatoron=False,
                padx=10,
                pady=4,
                relief="flat",
                cursor="hand2",
            )
            rb.pack(side="left", padx=3)

        tk.Button(
            right,
            text="Comparar MLP vs CNN",
            command=self._show_comparison_dialog,
            bg="#334155",
            fg="#FFFFFF",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side="left", padx=(10, 0))

    def _format_model_acc_short(self, key: str) -> str:
        info = self.metrics_data.get(key)
        if info and "best_test_accuracy" in info:
            return f"({info['best_test_accuracy'] * 100:.1f}%)"
        meta = self.model_meta.get(key, {})
        if "test_accuracy" in meta:
            return f"({meta['test_accuracy'] * 100:.1f}%)"
        return ""

    def _build_left_panel(self, parent: tk.Widget) -> None:
        card = tk.Frame(
            parent,
            bg=BG_CARD,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            padx=16,
            pady=14,
        )
        card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        tk.Label(
            card,
            text="1. Lienzo de entrada",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w")
        tk.Label(
            card,
            text="Dibujá una letra mayúscula con el mouse (o cargá una imagen).",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(0, 10))

        # Contenedor del lienzo 280x280
        canvas_border = tk.Frame(card, bg="#0F172A", padx=2, pady=2)
        canvas_border.pack(pady=(0, 10))

        self.draw_canvas = tk.Canvas(
            canvas_border,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="#000000",
            cursor="crosshair",
            highlightthickness=0,
        )
        self.draw_canvas.pack()

        self.draw_canvas.bind("<Button-1>", self._on_draw_start)
        self.draw_canvas.bind("<B1-Motion>", self._on_draw_move)
        self.draw_canvas.bind("<ButtonRelease-1>", self._on_draw_end)

        # Control de grosor del pincel
        brush_row = tk.Frame(card, bg=BG_CARD)
        brush_row.pack(fill="x", pady=(0, 10))
        tk.Label(
            brush_row,
            text="Grosor del trazo:",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        ).pack(side="left")
        tk.Scale(
            brush_row,
            from_=8,
            to=24,
            orient="horizontal",
            variable=self.brush_radius,
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            highlightthickness=0,
            troughcolor="#E2E8F0",
            length=180,
            showvalue=True,
        ).pack(side="right")

        # Botones principales: Reconocer y Borrar
        primary_btns = tk.Frame(card, bg=BG_CARD)
        primary_btns.pack(fill="x", pady=(0, 8))
        primary_btns.columnconfigure(0, weight=2)
        primary_btns.columnconfigure(1, weight=1)

        self.btn_recognize = tk.Button(
            primary_btns,
            text="Reconocer  (Enter)",
            command=self.recognize_canvas,
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            activebackground=ACCENT_BLUE_DARK,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 11, "bold"),
            relief="flat",
            pady=9,
            cursor="hand2",
        )
        self.btn_recognize.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.btn_clear = tk.Button(
            primary_btns,
            text="Borrar",
            command=self.clear_canvas,
            bg="#E2E8F0",
            fg=TEXT_PRIMARY,
            activebackground="#CBD5E1",
            font=("Segoe UI", 11, "bold"),
            relief="flat",
            pady=9,
            cursor="hand2",
        )
        self.btn_clear.grid(row=0, column=1, sticky="ew")

        # Botones secundarios: cargar archivo / ejemplo de prueba EMNIST
        secondary_btns = tk.Frame(card, bg=BG_CARD)
        secondary_btns.pack(fill="x")
        secondary_btns.columnconfigure(0, weight=1)
        secondary_btns.columnconfigure(1, weight=1)

        self.btn_load_file = tk.Button(
            secondary_btns,
            text="Cargar imagen...",
            command=self.load_image_from_file,
            bg="#F8FAFC",
            fg=TEXT_PRIMARY,
            activebackground="#E2E8F0",
            font=("Segoe UI", 9, "bold"),
            relief="solid",
            bd=1,
            pady=6,
            cursor="hand2",
        )
        self.btn_load_file.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.btn_sample = tk.Button(
            secondary_btns,
            text="Ejemplo EMNIST",
            command=self.load_random_emnist_sample,
            bg="#F8FAFC",
            fg=TEXT_PRIMARY,
            activebackground="#E2E8F0",
            font=("Segoe UI", 9, "bold"),
            relief="solid",
            bd=1,
            pady=6,
            cursor="hand2",
        )
        self.btn_sample.grid(row=0, column=1, sticky="ew")

    def _build_right_panel(self, parent: tk.Widget) -> None:
        right_col = tk.Frame(parent, bg=BG_MAIN)
        right_col.grid(row=0, column=1, sticky="nsew")
        right_col.columnconfigure(0, weight=1)
        right_col.rowconfigure(0, weight=1)
        right_col.rowconfigure(1, weight=0)

        # Fila superior derecha: Resultado + Vista 28x28 lado a lado
        top_card = tk.Frame(
            right_col,
            bg=BG_CARD,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            padx=16,
            pady=14,
        )
        top_card.grid(row=0, column=0, sticky="nsew", pady=(0, 12))
        top_card.columnconfigure(0, weight=3, minsize=340)
        top_card.columnconfigure(1, weight=2, minsize=210)

        # Columna resultado + Top 3
        pred_frame = tk.Frame(top_card, bg=BG_CARD)
        pred_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        tk.Label(
            pred_frame,
            text="2. Resultado de la red neuronal",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w")

        hero_box = tk.Frame(pred_frame, bg="#F8FAFC", highlightbackground="#E2E8F0", highlightthickness=1, padx=14, pady=8)
        hero_box.pack(fill="x", pady=(10, 12))

        self.lbl_pred_letter = tk.Label(
            hero_box,
            text="—",
            bg="#F8FAFC",
            fg=ACCENT_BLUE,
            font=("Segoe UI", 48, "bold"),
            width=2,
        )
        self.lbl_pred_letter.pack(side="left", padx=(4, 14))

        hero_info = tk.Frame(hero_box, bg="#F8FAFC")
        hero_info.pack(side="left", fill="both", expand=True)
        tk.Label(
            hero_info,
            text="Letra reconocida",
            bg="#F8FAFC",
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(6, 0))
        self.lbl_pred_conf = tk.Label(
            hero_info,
            text="Confianza: —",
            bg="#F8FAFC",
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 13, "bold"),
        )
        self.lbl_pred_conf.pack(anchor="w", pady=(2, 0))
        self.lbl_model_used = tk.Label(
            hero_info,
            text="",
            bg="#F8FAFC",
            fg=TEXT_MUTED,
            font=("Segoe UI", 8),
        )
        self.lbl_model_used.pack(anchor="w")

        # Top 3 más probables
        tk.Label(
            pred_frame,
            text="Top 3 letras más probables",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(2, 6))

        self.top3_rows: list[tuple[tk.Label, tk.Canvas, tk.Label]] = []
        bar_colors = [ACCENT_BLUE, "#64748B", "#94A3B8"]
        for rank in range(3):
            row = tk.Frame(pred_frame, bg=BG_CARD)
            row.pack(fill="x", pady=3)

            lbl_l = tk.Label(
                row,
                text=f"{rank + 1}°  —",
                bg=BG_CARD,
                fg=TEXT_PRIMARY,
                font=("Consolas", 11, "bold"),
                width=6,
                anchor="w",
            )
            lbl_l.pack(side="left")

            bar = tk.Canvas(row, width=170, height=18, bg="#E2E8F0", highlightthickness=0)
            bar.pack(side="left", fill="x", expand=True, padx=6)
            bar.bar_color = bar_colors[rank]  # type: ignore[attr-defined]

            lbl_p = tk.Label(
                row,
                text="0.0%",
                bg=BG_CARD,
                fg=TEXT_MUTED,
                font=("Consolas", 10, "bold"),
                width=7,
                anchor="e",
            )
            lbl_p.pack(side="right")
            self.top3_rows.append((lbl_l, bar, lbl_p))

        # Columna Vista 28x28
        preview_frame = tk.Frame(top_card, bg=BG_CARD)
        preview_frame.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            preview_frame,
            text="Entrada a la red (28×28)",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="center")

        preview_border = tk.Frame(preview_frame, bg="#0F172A", padx=2, pady=2)
        preview_border.pack(pady=(12, 8))
        self.lbl_preview_28 = tk.Label(preview_border, bg="#000000", width=140, height=140)
        self.lbl_preview_28.pack()

        tk.Label(
            preview_frame,
            text="Imagen real recibida por la red:\nrecortada, centrada por masa\ny escalada a 28×28 píxeles.",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 8),
            justify="center",
        ).pack()

        # Tarjeta inferior derecha: «Para ir más allá» (correcciones y reentrenamiento)
        fb_card = tk.Frame(
            right_col,
            bg=BG_CARD,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            padx=16,
            pady=12,
        )
        fb_card.grid(row=1, column=0, sticky="ew")

        fb_header = tk.Frame(fb_card, bg=BG_CARD)
        fb_header.pack(fill="x")
        tk.Label(
            fb_header,
            text="3. Corrección y reentrenamiento (Para ir más allá)",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left")
        self.lbl_fb_count = tk.Label(
            fb_header,
            text="Correcciones guardadas: 0",
            bg="#EFF6FF",
            fg=ACCENT_BLUE_DARK,
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=2,
        )
        self.lbl_fb_count.pack(side="right")

        tk.Label(
            fb_card,
            text="Si la predicción falló, guardá el dibujo con la letra correcta y reentrená la red para medir la mejora.",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(4, 10))

        fb_btns = tk.Frame(fb_card, bg=BG_CARD)
        fb_btns.pack(fill="x")

        self.btn_wrong = tk.Button(
            fb_btns,
            text="La red se equivocó",
            command=self.open_correction_dialog,
            bg=ACCENT_RED,
            fg="#FFFFFF",
            activebackground="#B91C1C",
            activeforeground="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=12,
            pady=7,
            cursor="hand2",
        )
        self.btn_wrong.pack(side="left", padx=(0, 8))

        self.btn_retrain = tk.Button(
            fb_btns,
            text="Reentrenar y medir mejora",
            command=self.start_retraining,
            bg=ACCENT_GREEN,
            fg="#FFFFFF",
            activebackground="#047857",
            activeforeground="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=12,
            pady=7,
            cursor="hand2",
        )
        self.btn_retrain.pack(side="left", padx=(0, 8))

        self.btn_restore = tk.Button(
            fb_btns,
            text="Restaurar base",
            command=self.restore_original_weights,
            bg="#F1F5F9",
            fg=TEXT_MUTED,
            activebackground="#E2E8F0",
            font=("Segoe UI", 9),
            relief="solid",
            bd=1,
            padx=10,
            pady=6,
            cursor="hand2",
        )
        self.btn_restore.pack(side="right")

    def _build_word_panel(self, parent: tk.Widget) -> None:
        card = tk.Frame(
            parent,
            bg=BG_CARD,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            padx=16,
            pady=10,
        )
        card.pack(fill="x", padx=4, pady=(0, 6))

        top_row = tk.Frame(card, bg=BG_CARD)
        top_row.pack(fill="x", pady=(0, 8))

        tk.Label(
            top_row,
            text="4. Modo Palabra",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left", padx=(0, 14))

        ttk.Checkbutton(
            top_row,
            text="Activar Modo Palabra (agrega automáticamente al reconocer)",
            variable=self.word_mode,
            command=self._on_word_mode_toggled,
        ).pack(side="left", padx=(0, 14))

        ttk.Checkbutton(
            top_row,
            text="Limpiar lienzo al agregar",
            variable=self.auto_clear_word,
        ).pack(side="left")

        body_row = tk.Frame(card, bg=BG_CARD)
        body_row.pack(fill="x")

        self.word_entry = tk.Entry(
            body_row,
            textvariable=self.word_var,
            font=("Consolas", 18, "bold"),
            bg="#F8FAFC",
            fg=TEXT_PRIMARY,
            relief="solid",
            bd=1,
            state="readonly",
            readonlybackground="#F8FAFC",
        )
        self.word_entry.pack(side="left", fill="x", expand=True, padx=(0, 10), ipady=5)

        btn_specs = [
            ("+ Agregar letra", self.append_last_letter_to_word, ACCENT_BLUE, "#FFFFFF"),
            ("Espacio", self.append_space_to_word, "#E2E8F0", TEXT_PRIMARY),
            ("← Borrar última", self.backspace_word, "#E2E8F0", TEXT_PRIMARY),
            ("Limpiar", self.clear_word, "#FEE2E2", ACCENT_RED),
            ("Copiar", self.copy_word, "#F1F5F9", TEXT_PRIMARY),
        ]
        for text, cmd, bg, fg in btn_specs:
            tk.Button(
                body_row,
                text=text,
                command=cmd,
                bg=bg,
                fg=fg,
                font=("Segoe UI", 9, "bold"),
                relief="flat",
                padx=10,
                pady=7,
                cursor="hand2",
            ).pack(side="left", padx=2)

    def _build_full_word_tab(self, parent: tk.Widget) -> None:
        """Construye la pestaña de reconocimiento de palabras completas por segmentación."""
        # Tarjeta superior: lienzo ancho 960x240 + controles
        draw_card = tk.Frame(
            parent,
            bg=BG_CARD,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            padx=16,
            pady=12,
        )
        draw_card.pack(fill="x", padx=4, pady=(10, 8))

        hdr = tk.Frame(draw_card, bg=BG_CARD)
        hdr.pack(fill="x", pady=(0, 6))
        tk.Label(
            hdr,
            text="1. Escribí una palabra completa en imprenta (letras separadas)",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 12, "bold"),
        ).pack(side="left")
        tk.Label(
            hdr,
            text="Usa tu misma red CNN/MLP segmentando cada carácter automáticamente",
            bg="#EFF6FF",
            fg=ACCENT_BLUE_DARK,
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=2,
        ).pack(side="right")

        tk.Label(
            draw_card,
            text="Consejo: dejá una pequeña separación entre letras (sin que se toquen) y un espacio más ancho entre palabras.",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(0, 8))

        canvas_wrap = tk.Frame(draw_card, bg="#0F172A", padx=2, pady=2)
        canvas_wrap.pack(anchor="center", pady=(0, 10))

        self.word_draw_canvas = tk.Canvas(
            canvas_wrap,
            width=WORD_CANVAS_WIDTH,
            height=WORD_CANVAS_HEIGHT,
            bg="#000000",
            cursor="crosshair",
            highlightthickness=0,
        )
        self.word_draw_canvas.pack()
        self.word_draw_canvas.bind("<Button-1>", self._on_word_draw_start)
        self.word_draw_canvas.bind("<B1-Motion>", self._on_word_draw_move)
        self.word_draw_canvas.bind("<ButtonRelease-1>", self._on_word_draw_end)

        ctrl_row = tk.Frame(draw_card, bg=BG_CARD)
        ctrl_row.pack(fill="x")

        self.btn_word_recognize = tk.Button(
            ctrl_row,
            text="Reconocer palabra  (Enter)",
            command=self.recognize_full_word,
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            activebackground=ACCENT_BLUE_DARK,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=18,
            pady=8,
            cursor="hand2",
        )
        self.btn_word_recognize.pack(side="left", padx=(0, 8))

        self.btn_word_clear = tk.Button(
            ctrl_row,
            text="Borrar lienzo",
            command=self.clear_full_word_canvas,
            bg="#E2E8F0",
            fg=TEXT_PRIMARY,
            activebackground="#CBD5E1",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=14,
            pady=8,
            cursor="hand2",
        )
        self.btn_word_clear.pack(side="left", padx=(0, 8))

        self.btn_word_load = tk.Button(
            ctrl_row,
            text="Cargar imagen de palabra...",
            command=self.load_word_image_from_file,
            bg="#F8FAFC",
            fg=TEXT_PRIMARY,
            activebackground="#E2E8F0",
            font=("Segoe UI", 9, "bold"),
            relief="solid",
            bd=1,
            padx=12,
            pady=7,
            cursor="hand2",
        )
        self.btn_word_load.pack(side="left", padx=(0, 16))

        tk.Scale(
            ctrl_row,
            from_=6,
            to=18,
            orient="horizontal",
            variable=self.word_brush_radius,
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            highlightthickness=0,
            troughcolor="#E2E8F0",
            length=150,
            showvalue=True,
        ).pack(side="right")
        tk.Label(
            ctrl_row,
            text="Grosor del trazo:",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        ).pack(side="right", padx=(0, 6))

        # Tarjeta inferior: Palabra reconocida + tira de caracteres segmentados 28x28
        res_card = tk.Frame(
            parent,
            bg=BG_CARD,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            padx=16,
            pady=12,
        )
        res_card.pack(fill="both", expand=True, padx=4, pady=(0, 6))

        res_top = tk.Frame(res_card, bg=BG_CARD)
        res_top.pack(fill="x", pady=(0, 8))

        tk.Label(
            res_top,
            text="2. Palabra reconocida",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left")

        tk.Label(
            res_top,
            textvariable=self.full_word_meta_var,
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        ).pack(side="right")

        out_row = tk.Frame(res_card, bg=BG_CARD)
        out_row.pack(fill="x", pady=(0, 10))

        self.full_word_entry = tk.Entry(
            out_row,
            textvariable=self.full_word_result_var,
            font=("Consolas", 22, "bold"),
            bg="#F8FAFC",
            fg=ACCENT_BLUE_DARK,
            relief="solid",
            bd=1,
            state="readonly",
            readonlybackground="#F8FAFC",
        )
        self.full_word_entry.pack(side="left", fill="x", expand=True, padx=(0, 10), ipady=5)

        tk.Button(
            out_row,
            text="Copiar resultado",
            command=self.copy_full_word_result,
            bg="#F1F5F9",
            fg=TEXT_PRIMARY,
            activebackground="#E2E8F0",
            font=("Segoe UI", 9, "bold"),
            relief="solid",
            bd=1,
            padx=12,
            pady=8,
            cursor="hand2",
        ).pack(side="right")

        tk.Label(
            res_card,
            text="Caracteres segmentados tal como ingresan a la red (28×28 px · clic en una letra para corregirla):",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 4))

        strip_outer = tk.Frame(res_card, bg="#F8FAFC", highlightbackground="#E2E8F0", highlightthickness=1)
        strip_outer.pack(fill="both", expand=True)

        self.seg_canvas = tk.Canvas(strip_outer, bg="#F8FAFC", height=112, highlightthickness=0)
        self.seg_scrollbar = ttk.Scrollbar(strip_outer, orient="horizontal", command=self.seg_canvas.xview)
        self.seg_canvas.configure(xscrollcommand=self.seg_scrollbar.set)

        self.seg_scrollbar.pack(side="bottom", fill="x")
        self.seg_canvas.pack(side="top", fill="both", expand=True)

        self.seg_inner = tk.Frame(self.seg_canvas, bg="#F8FAFC")
        self.seg_canvas.create_window((0, 0), window=self.seg_inner, anchor="nw")
        self.seg_inner.bind(
            "<Configure>",
            lambda _e: self.seg_canvas.configure(scrollregion=self.seg_canvas.bbox("all")),
        )
        self._render_empty_segment_strip()

        # Barra de corrección y reentrenamiento en la pestaña de palabra completa
        fb_word_row = tk.Frame(res_card, bg=BG_CARD)
        fb_word_row.pack(fill="x", pady=(8, 0))

        self.btn_word_wrong = tk.Button(
            fb_word_row,
            text="La red se equivocó (Corregir palabra)",
            command=self.open_word_correction_dialog,
            bg=ACCENT_RED,
            fg="#FFFFFF",
            activebackground="#B91C1C",
            activeforeground="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_word_wrong.pack(side="left", padx=(0, 8))

        self.btn_word_retrain = tk.Button(
            fb_word_row,
            text="Reentrenar y medir mejora",
            command=self.start_retraining,
            bg=ACCENT_GREEN,
            fg="#FFFFFF",
            activebackground="#047857",
            activeforeground="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_word_retrain.pack(side="left", padx=(0, 8))

        self.lbl_word_fb_count = tk.Label(
            fb_word_row,
            text="Correcciones guardadas: 0",
            bg="#EFF6FF",
            fg=ACCENT_BLUE_DARK,
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=4,
        )
        self.lbl_word_fb_count.pack(side="left", padx=(4, 0))

        self.btn_word_restore = tk.Button(
            fb_word_row,
            text="Restaurar base",
            command=self.restore_original_weights,
            bg="#F1F5F9",
            fg=TEXT_MUTED,
            activebackground="#E2E8F0",
            font=("Segoe UI", 9),
            relief="solid",
            bd=1,
            padx=10,
            pady=5,
            cursor="hand2",
        )
        self.btn_word_restore.pack(side="right")

    def _build_status_bar(self) -> None:
        bar = tk.Frame(self, bg="#E2E8F0", height=28)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)

        tk.Label(
            bar,
            textvariable=self.status_var,
            bg="#E2E8F0",
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 9),
            anchor="w",
            padx=12,
        ).pack(side="left", fill="x", expand=True)

        device_text = "GPU (CUDA)" if self.device.type == "cuda" else "CPU"
        tk.Label(
            bar,
            text=f"Motor PyTorch · {device_text}",
            bg="#E2E8F0",
            fg=TEXT_MUTED,
            font=("Segoe UI", 8, "bold"),
            padx=12,
        ).pack(side="right")

    def _is_word_tab_active(self) -> bool:
        try:
            return self.notebook.index(self.notebook.select()) == 1
        except Exception:
            return False

    def _bind_shortcuts(self) -> None:
        self.bind("<Return>", lambda _e: self.recognize_full_word() if self._is_word_tab_active() else self.recognize_canvas())
        self.bind("<Escape>", lambda _e: self.clear_full_word_canvas() if self._is_word_tab_active() else self.clear_canvas())
        self.bind("<Delete>", lambda _e: self.clear_full_word_canvas() if self._is_word_tab_active() else self.clear_canvas())

    # ------------------------------------------------------------------
    # Dibujo en el lienzo
    # ------------------------------------------------------------------
    def _draw_point(self, x: int, y: int) -> None:
        r = self.brush_radius.get()
        self.draw_canvas.create_oval(
            x - r, y - r, x + r, y + r, fill="#FFFFFF", outline="#FFFFFF"
        )
        self.pil_draw.ellipse((x - r, y - r, x + r, y + r), fill=255)

    def _on_draw_start(self, event: tk.Event) -> None:
        self._last_xy = (event.x, event.y)
        self._draw_point(event.x, event.y)

    def _on_draw_move(self, event: tk.Event) -> None:
        if self._last_xy is None:
            self._on_draw_start(event)
            return
        x0, y0 = self._last_xy
        x1, y1 = event.x, event.y
        r = self.brush_radius.get()
        width = r * 2

        self.draw_canvas.create_line(
            x0,
            y0,
            x1,
            y1,
            fill="#FFFFFF",
            width=width,
            capstyle=tk.ROUND,
            smooth=True,
        )
        self.pil_draw.line((x0, y0, x1, y1), fill=255, width=width)
        self.pil_draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=255)
        self._last_xy = (x1, y1)

    def _on_draw_end(self, _event: tk.Event) -> None:
        self._last_xy = None

    def clear_canvas(self, keep_status: bool = False) -> None:
        self.draw_canvas.delete("all")
        self._canvas_bg_photo = None
        self.pil_canvas = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.pil_draw = ImageDraw.Draw(self.pil_canvas)
        self._last_xy = None

        self.last_arr_28x28 = None
        self.last_pred_letter = None
        self.last_pred_conf = 0.0
        self.last_top3 = []

        self.lbl_pred_letter.config(text="—")
        self.lbl_pred_conf.config(text="Confianza: —")
        self.lbl_model_used.config(text="")
        self._update_top3_bars([])
        self._render_empty_preview()

        if not keep_status:
            self.status_var.set("Lienzo limpio. Dibujá una nueva letra mayúscula.")

    def _display_array_on_canvas(self, arr_28x28: np.ndarray) -> None:
        """Muestra una matriz 28x28 en el lienzo principal (para imágenes o muestras EMNIST)."""
        self.draw_canvas.delete("all")
        pil_28 = array_to_pil_28x28(arr_28x28)
        pil_large = pil_28.resize((CANVAS_SIZE, CANVAS_SIZE), resample=Image.Resampling.BILINEAR)
        self.pil_canvas = pil_large.copy()
        self.pil_draw = ImageDraw.Draw(self.pil_canvas)

        self._canvas_bg_photo = ImageTk.PhotoImage(pil_large)
        self.draw_canvas.create_image(0, 0, anchor="nw", image=self._canvas_bg_photo)

    # ------------------------------------------------------------------
    # Inferencia y visualización 28x28
    # ------------------------------------------------------------------
    def _get_active_model(self) -> tuple[str, Any] | None:
        key = self.selected_model.get()
        if key not in self.models:
            messagebox.showerror(
                "Modelo no disponible",
                f"El modelo {MODEL_LABELS.get(key, key)} no está cargado.\n"
                "Ejecutá 'python -m src.train' para generar los archivos .pt en 'models/'.",
            )
            return None
        return key, self.models[key]

    def _run_prediction_on_array(self, arr_28x28: np.ndarray, source_note: str = "") -> None:
        active = self._get_active_model()
        if active is None:
            return
        model_key, model = active

        best_letter, best_conf, top3 = predict_array(model, arr_28x28, self.device, top_k=3)
        self.last_arr_28x28 = arr_28x28
        self.last_pred_letter = best_letter
        self.last_pred_conf = best_conf
        self.last_top3 = top3

        self.lbl_pred_letter.config(text=best_letter)
        self.lbl_pred_conf.config(text=f"Confianza: {best_conf * 100:.1f}%")
        self.lbl_model_used.config(text=f"Modelo: {MODEL_LABELS[model_key]}")
        self._update_top3_bars(top3)
        self._render_28x28_preview(arr_28x28)

        note_prefix = f"{source_note} · " if source_note else ""
        self.status_var.set(
            f"{note_prefix}Predicción ({model_key.upper()}): «{best_letter}» ({best_conf * 100:.1f}%)."
        )

        if self.word_mode.get():
            self.word_var.set(self.word_var.get() + best_letter)
            self.status_var.set(
                f"Modo Palabra: se agregó «{best_letter}» ({best_conf * 100:.1f}%) → {self.word_var.get()}"
            )
            if self.auto_clear_word.get():
                # Limpia el lienzo pero mantiene visible la última predicción y la vista 28x28
                self.draw_canvas.delete("all")
                self._canvas_bg_photo = None
                self.pil_canvas = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
                self.pil_draw = ImageDraw.Draw(self.pil_canvas)

    def recognize_canvas(self) -> None:
        if self._is_retraining:
            messagebox.showinfo("Reentrenamiento en curso", "Esperá a que finalice el reentrenamiento.")
            return
        try:
            arr_28x28 = preprocess_pil_image(self.pil_canvas, auto_invert=False)
        except EmptyDrawingError as exc:
            self.status_var.set(str(exc))
            messagebox.showwarning("Lienzo vacío", str(exc))
            return
        except Exception as exc:
            self.status_var.set(f"Error al procesar el dibujo: {exc}")
            messagebox.showerror("Error inesperado", f"No se pudo procesar el dibujo:\n{exc}")
            return

        self._run_prediction_on_array(arr_28x28)

    def load_image_from_file(self) -> None:
        if self._is_retraining:
            return
        filepath = filedialog.askopenfilename(
            title="Seleccionar imagen con una letra",
            filetypes=[
                ("Imágenes", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if not filepath:
            return

        try:
            arr_28x28 = preprocess_image_file(filepath)
        except InvalidImageError as exc:
            self.status_var.set("Error: archivo de imagen inválido.")
            messagebox.showerror("Archivo inválido", str(exc))
            return
        except EmptyDrawingError as exc:
            self.status_var.set("Error: la imagen cargada no contiene ningún trazo.")
            messagebox.showwarning("Imagen vacía", str(exc))
            return
        except Exception as exc:
            self.status_var.set(f"Error al abrir imagen: {exc}")
            messagebox.showerror("Error al cargar archivo", f"No se pudo leer el archivo:\n{exc}")
            return

        self._display_array_on_canvas(arr_28x28)
        self._run_prediction_on_array(arr_28x28, source_note="Imagen cargada")

    def load_random_emnist_sample(self) -> None:
        if self._is_retraining:
            return
        try:
            arr_28x28, true_letter = get_random_test_sample()
        except Exception as exc:
            messagebox.showerror(
                "Error al cargar EMNIST",
                f"No se pudo obtener una muestra del conjunto de prueba EMNIST:\n{exc}",
            )
            return

        self._display_array_on_canvas(arr_28x28)
        self._run_prediction_on_array(arr_28x28, source_note=f"Prueba EMNIST (real: {true_letter})")

    def _on_model_changed(self) -> None:
        key = self.selected_model.get()
        if key not in self.models:
            messagebox.showwarning(
                "Modelo no entrenado",
                f"El modelo {MODEL_LABELS[key]} todavía no existe en disco.\n"
                "Ejecutá 'python -m src.train' para entrenarlo.",
            )
            fallback = "cnn" if "cnn" in self.models else "mlp"
            if fallback in self.models:
                self.selected_model.set(fallback)
            return

        self.status_var.set(f"Modelo activo cambiado a {MODEL_LABELS[key]}.")
        # Si ya hay una imagen evaluada en pestaña 1, re-evaluamos sin volver a agregar al modo palabra
        if self.last_arr_28x28 is not None:
            saved_word_mode = self.word_mode.get()
            self.word_mode.set(False)
            self._run_prediction_on_array(self.last_arr_28x28, source_note="Re-evaluado")
            self.word_mode.set(saved_word_mode)
        # Si ya hay una palabra segmentada en pestaña 2, también la re-evaluamos con el nuevo modelo
        if self.last_word_segments:
            self._evaluate_word_segments(self.last_word_segments, source_note="Re-evaluado")

    def _update_top3_bars(self, top3: list[tuple[str, float]]) -> None:
        self.update_idletasks()
        for idx, (lbl_l, bar, lbl_p) in enumerate(self.top3_rows):
            bar.delete("all")
            if idx < len(top3):
                letter, prob = top3[idx]
                lbl_l.config(text=f"{idx + 1}°  {letter}")
                lbl_p.config(text=f"{prob * 100:5.1f}%")
                w = max(bar.winfo_width(), 160)
                fill_w = max(2, int(w * prob))
                bar.create_rectangle(0, 0, fill_w, 18, fill=bar.bar_color, outline="")  # type: ignore[attr-defined]
            else:
                lbl_l.config(text=f"{idx + 1}°  —")
                lbl_p.config(text="  0.0%")

    def _render_empty_preview(self) -> None:
        blank = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), color=0)
        zoomed = blank.resize((140, 140), resample=Image.Resampling.NEAREST)
        self._preview_photo = ImageTk.PhotoImage(zoomed)
        self.lbl_preview_28.config(image=self._preview_photo)

    def _render_28x28_preview(self, arr_28x28: np.ndarray) -> None:
        pil_28 = array_to_pil_28x28(arr_28x28)
        zoomed = pil_28.resize((140, 140), resample=Image.Resampling.NEAREST)
        self._preview_photo = ImageTk.PhotoImage(zoomed)
        self.lbl_preview_28.config(image=self._preview_photo)

    # ------------------------------------------------------------------
    # Modo Palabra
    # ------------------------------------------------------------------
    def _on_word_mode_toggled(self) -> None:
        if self.word_mode.get():
            self.status_var.set("Modo Palabra ACTIVADO: cada letra reconocida se agregará a la palabra.")
        else:
            self.status_var.set("Modo Palabra desactivado.")

    def append_last_letter_to_word(self) -> None:
        if not self.last_pred_letter:
            messagebox.showinfo("Sin letra reconocida", "Primero reconocé una letra antes de agregarla.")
            return
        self.word_var.set(self.word_var.get() + self.last_pred_letter)
        self.status_var.set(f"Se agregó «{self.last_pred_letter}» a la palabra.")

    def append_space_to_word(self) -> None:
        if self.word_var.get():
            self.word_var.set(self.word_var.get() + " ")

    def backspace_word(self) -> None:
        current = self.word_var.get()
        if current:
            self.word_var.set(current[:-1])

    def clear_word(self) -> None:
        self.word_var.set("")
        self.status_var.set("Palabra limpiada.")

    def copy_word(self) -> None:
        word = self.word_var.get()
        if not word:
            messagebox.showinfo("Palabra vacía", "No hay texto para copiar todavía.")
            return
        self.clipboard_clear()
        self.clipboard_append(word)
        self.status_var.set(f"Palabra copiada al portapapeles: «{word}»")

    # ------------------------------------------------------------------
    # Para ir más allá: «La red se equivocó» y reentrenamiento
    # ------------------------------------------------------------------
    def _refresh_feedback_counter(self) -> None:
        count = get_feedback_count()
        text = f"Correcciones guardadas: {count}"
        self.lbl_fb_count.config(text=text)
        if hasattr(self, "lbl_word_fb_count"):
            self.lbl_word_fb_count.config(text=text)

    def open_correction_dialog(self) -> None:
        if self._is_retraining:
            return
        if self.last_arr_28x28 is None or self.last_pred_letter is None:
            messagebox.showinfo(
                "Sin predicción previa",
                "Primero dibujá o cargá una letra y presioná «Reconocer».\n"
                "Si la red se equivoca, usá este botón para indicar la letra correcta.",
            )
            return

        dialog = tk.Toplevel(self)
        dialog.title("La red se equivocó · Guardar corrección")
        dialog.configure(bg=BG_CARD)
        dialog.resizable(False, False)
        dialog.transient(self)
        dialog.grab_set()

        frame = tk.Frame(dialog, bg=BG_CARD, padx=18, pady=16)
        frame.pack(fill="both", expand=True)

        tk.Label(
            frame,
            text="Guardar ejemplo corregido",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w")

        info_row = tk.Frame(frame, bg=BG_CARD)
        info_row.pack(fill="x", pady=10)

        # Miniatura 28x28
        thumb_img = array_to_pil_28x28(self.last_arr_28x28).resize(
            (84, 84), resample=Image.Resampling.NEAREST
        )
        thumb_photo = ImageTk.PhotoImage(thumb_img)
        lbl_thumb = tk.Label(info_row, image=thumb_photo, bg="#000000", bd=2, relief="solid")
        lbl_thumb.image = thumb_photo  # type: ignore[attr-defined]
        lbl_thumb.pack(side="left", padx=(0, 14))

        meta_box = tk.Frame(info_row, bg=BG_CARD)
        meta_box.pack(side="left", fill="both", expand=True)
        tk.Label(
            meta_box,
            text=f"La red predijo: {self.last_pred_letter} ({self.last_pred_conf * 100:.1f}%)",
            bg=BG_CARD,
            fg=ACCENT_RED,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(6, 4))
        tk.Label(
            meta_box,
            text="Elegí la letra correcta (A–Z):",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 10),
        ).pack(anchor="w")

        chosen_var = tk.StringVar(value="")
        combo = ttk.Combobox(
            meta_box,
            textvariable=chosen_var,
            values=CLASSES,
            state="readonly",
            width=8,
            font=("Segoe UI", 12, "bold"),
        )
        combo.pack(anchor="w", pady=(6, 0))

        # Cuadrícula rápida A-Z para elegir con un solo clic
        grid_frame = tk.Frame(frame, bg=BG_CARD)
        grid_frame.pack(pady=(6, 12))
        for i, letter in enumerate(CLASSES):
            btn = tk.Button(
                grid_frame,
                text=letter,
                width=3,
                command=lambda ch=letter: chosen_var.set(ch),
                bg="#F1F5F9",
                fg=TEXT_PRIMARY,
                font=("Segoe UI", 9, "bold"),
                relief="flat",
                cursor="hand2",
            )
            btn.grid(row=i // 9, column=i % 9, padx=2, pady=2)

        def on_save() -> None:
            true_letter = chosen_var.get().strip().upper()
            if true_letter not in CLASSES:
                messagebox.showwarning(
                    "Falta elegir letra",
                    "Seleccioná la letra correcta entre A y Z antes de guardar.",
                    parent=dialog,
                )
                return
            try:
                assert self.last_arr_28x28 is not None and self.last_pred_letter is not None
                save_correction(
                    arr_28x28=self.last_arr_28x28,
                    predicted_letter=self.last_pred_letter,
                    true_letter=true_letter,
                    confidence=self.last_pred_conf,
                    model_type=self.selected_model.get(),
                )
            except Exception as exc:
                messagebox.showerror("Error al guardar", str(exc), parent=dialog)
                return

            self._refresh_feedback_counter()
            self.status_var.set(
                f"Corrección guardada: predijo «{self.last_pred_letter}», real «{true_letter}»."
            )
            dialog.destroy()

        btn_row = tk.Frame(frame, bg=BG_CARD)
        btn_row.pack(fill="x")
        tk.Button(
            btn_row,
            text="Guardar corrección",
            command=on_save,
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right")
        tk.Button(
            btn_row,
            text="Cancelar",
            command=dialog.destroy,
            bg="#E2E8F0",
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 10),
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for widget in (
            self.btn_recognize,
            self.btn_clear,
            self.btn_load_file,
            self.btn_sample,
            self.btn_wrong,
            self.btn_retrain,
            self.btn_restore,
            self.btn_word_recognize,
            self.btn_word_clear,
            self.btn_word_load,
            self.btn_word_wrong,
            self.btn_word_retrain,
            self.btn_word_restore,
        ):
            widget.config(state=state)

    def start_retraining(self) -> None:
        if self._is_retraining:
            return
        count = get_feedback_count()
        if count == 0:
            messagebox.showinfo(
                "Sin correcciones guardadas",
                "Aún no guardaste ningún dibujo corregido.\n\n"
                "Cuando la red se equivoque, presioná «La red se equivocó», "
                "indicá la letra correcta y luego volvé a presionar este botón.",
            )
            return

        model_key = self.selected_model.get()
        if model_key not in self.models:
            messagebox.showerror("Error", "No hay un modelo cargado para reentrenar.")
            return

        confirm = messagebox.askyesno(
            "Reentrenar con ejemplos corregidos",
            f"Se va a reentrenar (fine-tuning) el modelo {MODEL_LABELS[model_key]} "
            f"usando {count} ejemplo(s) corregido(s) + un buffer de EMNIST Letters.\n\n"
            "Al finalizar se mostrará la comparativa ANTES vs. DESPUÉS.\n"
            "¿Deseás continuar?",
        )
        if not confirm:
            return

        self._is_retraining = True
        self._set_controls_enabled(False)
        self.status_var.set("Iniciando reentrenamiento con correcciones...")

        def worker() -> None:
            try:
                report = retrain_with_feedback(
                    model_type=model_key,
                    epochs=6,
                    lr=5e-4,
                    progress_callback=lambda msg: self.after(0, self.status_var.set, msg),
                )
                self.after(0, self._on_retrain_success, model_key, report)
            except Exception as exc:
                self.after(0, self._on_retrain_error, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_retrain_success(self, model_key: str, report: dict[str, Any]) -> None:
        self._is_retraining = False
        self._set_controls_enabled(True)
        try:
            model, meta = load_checkpoint(model_key, MODEL_PATHS[model_key], device=self.device)
            self.models[model_key] = model
            self.model_meta[model_key] = meta
        except Exception as exc:
            messagebox.showerror("Error al recargar modelo", str(exc))
            return

        bf = report["before_feedback"]
        af = report["after_feedback"]
        before_emnist = report["before_emnist_acc"] * 100
        after_emnist = report["after_emnist_acc"] * 100
        delta_fb = (af["accuracy"] - bf["accuracy"]) * 100
        delta_conf = (af["avg_true_confidence"] - bf["avg_true_confidence"]) * 100

        self.status_var.set(
            f"Reentrenamiento listo en {report['elapsed_sec']}s · "
            f"Tus dibujos: {bf['accuracy']*100:.1f}% → {af['accuracy']*100:.1f}%"
        )

        # Re-evaluar el dibujo actual si había uno (en pestaña 1 y/o pestaña 2)
        if self.last_arr_28x28 is not None:
            saved_wm = self.word_mode.get()
            self.word_mode.set(False)
            self._run_prediction_on_array(self.last_arr_28x28, source_note="Modelo reentrenado")
            self.word_mode.set(saved_wm)
        if self.last_word_segments:
            self._evaluate_word_segments(self.last_word_segments, source_note="Modelo reentrenado")

        summary = (
            f"Modelo reentrenado: {report['model_label']}\n"
            f"Ejemplos corregidos usados: {report['feedback_count']}  |  "
            f"Tiempo: {report['elapsed_sec']} s\n\n"
            f"1) Precisión en tus dibujos corregidos:\n"
            f"   • ANTES:   {bf['correct']}/{bf['total']} ({bf['accuracy'] * 100:.1f}%)\n"
            f"   • DESPUÉS: {af['correct']}/{af['total']} ({af['accuracy'] * 100:.1f}%)\n"
            f"   • Mejora:  {delta_fb:+.1f} puntos porcentuales\n\n"
            f"2) Confianza promedio en la letra correcta:\n"
            f"   • ANTES:   {bf['avg_true_confidence'] * 100:.1f}%\n"
            f"   • DESPUÉS: {af['avg_true_confidence'] * 100:.1f}% ({delta_conf:+.1f}%)\n\n"
            f"3) Control de no-olvido (subconjunto EMNIST Test):\n"
            f"   • ANTES:   {before_emnist:.2f}%\n"
            f"   • DESPUÉS: {after_emnist:.2f}%\n"
        )
        messagebox.showinfo("Resultado del reentrenamiento (Antes vs. Después)", summary)

    def _on_retrain_error(self, error_msg: str) -> None:
        self._is_retraining = False
        self._set_controls_enabled(True)
        self.status_var.set("Error durante el reentrenamiento.")
        messagebox.showerror("Error al reentrenar", error_msg)

    def restore_original_weights(self) -> None:
        if self._is_retraining:
            return
        model_key = self.selected_model.get()
        confirm = messagebox.askyesno(
            "Restaurar modelo base",
            f"¿Querés restaurar los pesos originales de {MODEL_LABELS[model_key]} "
            "previos a cualquier reentrenamiento con correcciones?",
        )
        if not confirm:
            return

        if restore_base_model(model_key):
            model, meta = load_checkpoint(model_key, MODEL_PATHS[model_key], device=self.device)
            self.models[model_key] = model
            self.model_meta[model_key] = meta
            if self.last_word_segments:
                self._evaluate_word_segments(self.last_word_segments, source_note="Modelo base")
            self.status_var.set(f"Se restauró el modelo base de {MODEL_LABELS[model_key]}.")
            messagebox.showinfo("Modelo restaurado", "Se restauraron los pesos originales correctamente.")
        else:
            messagebox.showinfo(
                "Sin copia base",
                "Este modelo todavía no fue modificado respecto a su entrenamiento inicial.",
            )

    def _show_comparison_dialog(self) -> None:
        self.metrics_data = self._load_metrics_json()
        if not self.metrics_data or ("mlp" not in self.metrics_data and "cnn" not in self.metrics_data):
            messagebox.showinfo(
                "Comparativa no disponible",
                "Todavía no existe 'models/metrics.json'.\n"
                "Ejecutá 'python -m src.train' para entrenar MLP y CNN y generar la comparativa.",
            )
            return

        lines = ["Comparativa sobre EMNIST Letters (conjunto de prueba oficial):\n"]
        for key in ("mlp", "cnn"):
            info = self.metrics_data.get(key)
            if not info:
                continue
            hardest = ", ".join(f"{ch} ({acc*100:.0f}%)" for ch, acc in info.get("hardest_letters", []))
            easiest = ", ".join(f"{ch} ({acc*100:.0f}%)" for ch, acc in info.get("easiest_letters", []))
            lines.append(
                f"▸ {info['label']} ({key.upper()})\n"
                f"   • Test Accuracy:  {info['best_test_accuracy'] * 100:.2f}%\n"
                f"   • Test Loss:      {info['best_test_loss']:.4f}\n"
                f"   • Parámetros:     {info['num_params']:,}\n"
                f"   • Tiempo entren.: {info['train_time_sec']} s ({info['epochs']} épocas)\n"
                f"   • Más fáciles:    {easiest}\n"
                f"   • Más difíciles:  {hardest}\n"
            )

        if "mlp" in self.metrics_data and "cnn" in self.metrics_data:
            diff = (
                self.metrics_data["cnn"]["best_test_accuracy"]
                - self.metrics_data["mlp"]["best_test_accuracy"]
            ) * 100
            lines.append(
                f"Conclusión: La CNN supera al MLP en {diff:+.2f} puntos porcentuales "
                "porque las convoluciones capturan trazos y formas locales invariantes a pequeños desplazamientos."
            )

        messagebox.showinfo("Comparativa MLP vs CNN", "\n".join(lines))

    # ------------------------------------------------------------------
    # Pestaña 2: Reconocimiento de Palabra Completa (Segmentación)
    # ------------------------------------------------------------------
    def _draw_word_point(self, x: int, y: int) -> None:
        r = self.word_brush_radius.get()
        self.word_draw_canvas.create_oval(
            x - r, y - r, x + r, y + r, fill="#FFFFFF", outline="#FFFFFF", tags="ink"
        )
        self.pil_word_draw.ellipse((x - r, y - r, x + r, y + r), fill=255)

    def _on_word_draw_start(self, event: tk.Event) -> None:
        # Si había recuadros de una segmentación previa, los quitamos al seguir dibujando
        self.word_draw_canvas.delete("seg_overlay")
        self._word_last_xy = (event.x, event.y)
        self._draw_word_point(event.x, event.y)

    def _on_word_draw_move(self, event: tk.Event) -> None:
        if self._word_last_xy is None:
            self._on_word_draw_start(event)
            return
        x0, y0 = self._word_last_xy
        x1, y1 = event.x, event.y
        r = self.word_brush_radius.get()
        width = r * 2

        self.word_draw_canvas.create_line(
            x0,
            y0,
            x1,
            y1,
            fill="#FFFFFF",
            width=width,
            capstyle=tk.ROUND,
            smooth=True,
            tags="ink",
        )
        self.pil_word_draw.line((x0, y0, x1, y1), fill=255, width=width)
        self.pil_word_draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=255)
        self._word_last_xy = (x1, y1)

    def _on_word_draw_end(self, _event: tk.Event) -> None:
        self._word_last_xy = None

    def clear_full_word_canvas(self, keep_status: bool = False) -> None:
        self.word_draw_canvas.delete("all")
        self._word_bg_photo = None
        self.pil_word_canvas = Image.new("L", (WORD_CANVAS_WIDTH, WORD_CANVAS_HEIGHT), color=0)
        self.pil_word_draw = ImageDraw.Draw(self.pil_word_canvas)
        self._word_last_xy = None
        self.last_word_segments = None
        self.last_word_chars = []

        self.full_word_result_var.set("")
        self.full_word_meta_var.set("Escribí una palabra en imprenta y presioná Reconocer palabra.")
        self._render_empty_segment_strip()
        if not keep_status:
            self.status_var.set("Lienzo de palabra limpio. Escribí una nueva palabra en imprenta.")

    def _render_empty_segment_strip(self) -> None:
        for child in self.seg_inner.winfo_children():
            child.destroy()
        self._seg_preview_photos.clear()
        tk.Label(
            self.seg_inner,
            text="Acá aparecerán cada una de las letras segmentadas (28×28) con su predicción y confianza.",
            bg="#F8FAFC",
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "italic"),
            padx=14,
            pady=36,
        ).pack()

    def _render_segment_cards(self, characters: list[dict[str, Any]]) -> None:
        for child in self.seg_inner.winfo_children():
            child.destroy()
        self._seg_preview_photos.clear()

        for idx, ch in enumerate(characters, start=1):
            if ch.get("space_before"):
                sp_frame = tk.Frame(self.seg_inner, bg="#F8FAFC", width=28)
                sp_frame.pack(side="left", fill="y", padx=4, pady=8)
                tk.Label(
                    sp_frame,
                    text="␣\nesp.",
                    bg="#E2E8F0",
                    fg=TEXT_MUTED,
                    font=("Segoe UI", 8, "bold"),
                    padx=5,
                    pady=24,
                ).pack(expand=True)

            card = tk.Frame(
                self.seg_inner,
                bg=BG_CARD,
                highlightbackground=BORDER_COLOR,
                highlightthickness=1,
                padx=6,
                pady=5,
                cursor="hand2",
            )
            card.pack(side="left", padx=4, pady=5)

            pil_28 = array_to_pil_28x28(ch["array_28x28"]).resize(
                (52, 52), resample=Image.Resampling.NEAREST
            )
            photo = ImageTk.PhotoImage(pil_28)
            self._seg_preview_photos.append(photo)

            lbl_img = tk.Label(card, image=photo, bg="#000000", bd=1, relief="solid", cursor="hand2")
            lbl_img.pack()
            lbl_ch = tk.Label(
                card,
                text=f"#{idx}  {ch['letter']}",
                bg=BG_CARD,
                fg=ACCENT_BLUE_DARK,
                font=("Consolas", 11, "bold"),
                cursor="hand2",
            )
            lbl_ch.pack(pady=(2, 0))
            lbl_cf = tk.Label(
                card,
                text=f"{ch['confidence'] * 100:.0f}%",
                bg=BG_CARD,
                fg=TEXT_MUTED,
                font=("Segoe UI", 8),
                cursor="hand2",
            )
            lbl_cf.pack()

            # Clic directo en cualquier carácter segmentado para corregirlo en 1 paso
            for widget in (card, lbl_img, lbl_ch, lbl_cf):
                widget.bind(
                    "<Button-1>",
                    lambda _e, item=ch, pos=idx: self._open_single_segment_correction(item, pos),
                )

    def _draw_segmentation_overlays(self, characters: list[dict[str, Any]]) -> None:
        """Dibuja sobre el lienzo ancho los rectángulos de segmentación y la letra predicha."""
        self.word_draw_canvas.delete("seg_overlay")
        for idx, ch in enumerate(characters, start=1):
            x0, y0, x1, y1 = ch["bbox"]
            pad = 3
            rx0 = max(1, x0 - pad)
            ry0 = max(1, y0 - pad)
            rx1 = min(WORD_CANVAS_WIDTH - 1, x1 + pad)
            ry1 = min(WORD_CANVAS_HEIGHT - 1, y1 + pad)

            self.word_draw_canvas.create_rectangle(
                rx0,
                ry0,
                rx1,
                ry1,
                outline="#10B981",
                width=2,
                dash=(4, 2),
                tags="seg_overlay",
            )
            badge_y = ry0 - 11 if ry0 >= 22 else ry1 + 11
            badge_x = min(max(rx0 + 18, 22), WORD_CANVAS_WIDTH - 22)
            self.word_draw_canvas.create_rectangle(
                badge_x - 20,
                badge_y - 9,
                badge_x + 20,
                badge_y + 9,
                fill=ACCENT_BLUE,
                outline="",
                tags="seg_overlay",
            )
            self.word_draw_canvas.create_text(
                badge_x,
                badge_y,
                text=f"{idx}:{ch['letter']}",
                fill="#FFFFFF",
                font=("Consolas", 9, "bold"),
                tags="seg_overlay",
            )

    def _evaluate_word_segments(self, segments: list[dict[str, Any]], source_note: str = "") -> None:
        active = self._get_active_model()
        if active is None:
            return
        model_key, model = active

        result = predict_word_segments(model, segments, self.device, top_k=3)
        self.last_word_segments = segments

        text = result["text"]
        avg_conf = result["avg_confidence"]
        chars = result["characters"]
        self.last_word_chars = chars

        self.full_word_result_var.set(text)
        self.full_word_meta_var.set(
            f"Modelo: {MODEL_LABELS[model_key]}  |  "
            f"Letras detectadas: {len(chars)}  |  "
            f"Confianza media: {avg_conf * 100:.1f}%"
        )
        self._draw_segmentation_overlays(chars)
        self._render_segment_cards(chars)

        prefix = f"{source_note} · " if source_note else ""
        self.status_var.set(
            f"{prefix}Palabra reconocida ({model_key.upper()}): «{text}» ({len(chars)} letras, {avg_conf * 100:.1f}%)."
        )

    def recognize_full_word(self) -> None:
        if self._is_retraining:
            messagebox.showinfo("Reentrenamiento en curso", "Esperá a que finalice el reentrenamiento.")
            return
        try:
            segments = segment_word_pil_image(self.pil_word_canvas, auto_invert=False)
        except EmptyDrawingError as exc:
            self.status_var.set(str(exc))
            messagebox.showwarning("Lienzo vacío", str(exc))
            return
        except Exception as exc:
            self.status_var.set(f"Error al segmentar la palabra: {exc}")
            messagebox.showerror("Error inesperado", f"No se pudo segmentar la palabra:\n{exc}")
            return

        self._evaluate_word_segments(segments)

    def load_word_image_from_file(self) -> None:
        if self._is_retraining:
            return
        filepath = filedialog.askopenfilename(
            title="Seleccionar imagen con una palabra en imprenta",
            filetypes=[
                ("Imágenes", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if not filepath:
            return

        try:
            loaded_img, _ = segment_word_image_file(filepath)
        except InvalidImageError as exc:
            self.status_var.set("Error: archivo de imagen inválido.")
            messagebox.showerror("Archivo inválido", str(exc))
            return
        except EmptyDrawingError as exc:
            self.status_var.set("Error: la imagen cargada no contiene trazos.")
            messagebox.showwarning("Imagen vacía", str(exc))
            return
        except Exception as exc:
            self.status_var.set(f"Error al abrir imagen: {exc}")
            messagebox.showerror("Error al cargar archivo", f"No se pudo leer el archivo:\n{exc}")
            return

        # Normalizar y encajar la imagen en el lienzo ancho 960x240 para que coincidan los recuadros
        gray = loaded_img.convert("L")
        arr = np.asarray(gray, dtype=np.float32)
        border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        if float(np.median(border)) > 127.0:
            arr = 255.0 - arr
        bg_level = float(np.percentile(arr, 30))
        arr = np.clip(arr - bg_level, 0.0, 255.0)
        if float(arr.max()) > 0.0:
            arr = (arr / float(arr.max())) * 255.0
        clean_gray = Image.fromarray(arr.astype(np.uint8), mode="L")

        iw, ih = clean_gray.size
        scale = min((WORD_CANVAS_WIDTH - 24) / max(1, iw), (WORD_CANVAS_HEIGHT - 24) / max(1, ih))
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        resized = clean_gray.resize((nw, nh), resample=Image.Resampling.LANCZOS)

        canvas_img = Image.new("L", (WORD_CANVAS_WIDTH, WORD_CANVAS_HEIGHT), color=0)
        canvas_img.paste(resized, ((WORD_CANVAS_WIDTH - nw) // 2, (WORD_CANVAS_HEIGHT - nh) // 2))

        self.word_draw_canvas.delete("all")
        self.pil_word_canvas = canvas_img.copy()
        self.pil_word_draw = ImageDraw.Draw(self.pil_word_canvas)
        self._word_bg_photo = ImageTk.PhotoImage(canvas_img)
        self.word_draw_canvas.create_image(0, 0, anchor="nw", image=self._word_bg_photo)

        segments = segment_word_pil_image(self.pil_word_canvas, auto_invert=False)
        self._evaluate_word_segments(segments, source_note="Imagen de palabra cargada")

    def copy_full_word_result(self) -> None:
        text = self.full_word_result_var.get()
        if not text:
            messagebox.showinfo("Sin resultado", "Todavía no hay una palabra reconocida para copiar.")
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.status_var.set(f"Palabra copiada al portapapeles: «{text}»")

    def _open_single_segment_correction(self, char_info: dict[str, Any], index: int) -> None:
        """Abre un diálogo rápido para corregir una sola letra segmentada de la palabra."""
        if self._is_retraining:
            return
        dialog = tk.Toplevel(self)
        dialog.title(f"Corregir letra #{index} de la palabra")
        dialog.configure(bg=BG_CARD)
        dialog.resizable(False, False)
        dialog.transient(self)
        dialog.grab_set()

        frame = tk.Frame(dialog, bg=BG_CARD, padx=18, pady=16)
        frame.pack(fill="both", expand=True)

        tk.Label(
            frame,
            text=f"Corregir carácter segmentado #{index}",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w")

        info_row = tk.Frame(frame, bg=BG_CARD)
        info_row.pack(fill="x", pady=10)

        thumb_img = array_to_pil_28x28(char_info["array_28x28"]).resize(
            (84, 84), resample=Image.Resampling.NEAREST
        )
        thumb_photo = ImageTk.PhotoImage(thumb_img)
        lbl_thumb = tk.Label(info_row, image=thumb_photo, bg="#000000", bd=2, relief="solid")
        lbl_thumb.image = thumb_photo  # type: ignore[attr-defined]
        lbl_thumb.pack(side="left", padx=(0, 14))

        meta_box = tk.Frame(info_row, bg=BG_CARD)
        meta_box.pack(side="left", fill="both", expand=True)
        tk.Label(
            meta_box,
            text=f"Predicción actual: {char_info['letter']} ({char_info['confidence'] * 100:.1f}%)",
            bg=BG_CARD,
            fg=ACCENT_RED,
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(6, 4))
        tk.Label(
            meta_box,
            text="Letra correcta (A–Z):",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 10),
        ).pack(anchor="w")

        chosen_var = tk.StringVar(value="")
        ttk.Combobox(
            meta_box,
            textvariable=chosen_var,
            values=CLASSES,
            state="readonly",
            width=8,
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w", pady=(6, 0))

        grid_frame = tk.Frame(frame, bg=BG_CARD)
        grid_frame.pack(pady=(6, 12))
        for i, letter in enumerate(CLASSES):
            tk.Button(
                grid_frame,
                text=letter,
                width=3,
                command=lambda ch=letter: chosen_var.set(ch),
                bg="#F1F5F9",
                fg=TEXT_PRIMARY,
                font=("Segoe UI", 9, "bold"),
                relief="flat",
                cursor="hand2",
            ).grid(row=i // 9, column=i % 9, padx=2, pady=2)

        def on_save() -> None:
            true_letter = chosen_var.get().strip().upper()
            if true_letter not in CLASSES:
                messagebox.showwarning(
                    "Falta elegir letra",
                    "Seleccioná la letra correcta entre A y Z antes de guardar.",
                    parent=dialog,
                )
                return
            try:
                save_correction(
                    arr_28x28=char_info["array_28x28"],
                    predicted_letter=char_info["letter"],
                    true_letter=true_letter,
                    confidence=char_info["confidence"],
                    model_type=self.selected_model.get(),
                )
            except Exception as exc:
                messagebox.showerror("Error al guardar", str(exc), parent=dialog)
                return

            self._refresh_feedback_counter()
            self.status_var.set(
                f"Corrección guardada (letra #{index}): predijo «{char_info['letter']}», real «{true_letter}»."
            )
            dialog.destroy()

        btn_row = tk.Frame(frame, bg=BG_CARD)
        btn_row.pack(fill="x")
        tk.Button(
            btn_row,
            text="Guardar corrección",
            command=on_save,
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right")
        tk.Button(
            btn_row,
            text="Cancelar",
            command=dialog.destroy,
            bg="#E2E8F0",
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 10),
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))

    def open_word_correction_dialog(self) -> None:
        """Permite corregir una o varias letras de la palabra reconocida y guardarlas para reentrenar."""
        if self._is_retraining:
            return
        if not self.last_word_chars:
            messagebox.showinfo(
                "Sin palabra reconocida",
                "Primero escribí o cargá una palabra y presioná «Reconocer palabra».\n"
                "Luego podrás corregir las letras equivocadas y reentrenar la red.",
            )
            return

        chars = self.last_word_chars
        dialog = tk.Toplevel(self)
        dialog.title("Corregir palabra · Guardar ejemplos para reentrenar")
        dialog.configure(bg=BG_CARD)
        dialog.transient(self)
        dialog.grab_set()

        frame = tk.Frame(dialog, bg=BG_CARD, padx=18, pady=14)
        frame.pack(fill="both", expand=True)

        tk.Label(
            frame,
            text="Corregir letras de la palabra reconocida",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w")
        tk.Label(
            frame,
            text="Escribí la palabra correcta (sin espacios) o ajustá letra por letra abajo:",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 8))

        # Entrada rápida sincronizada con los selectores de cada carácter
        quick_row = tk.Frame(frame, bg=BG_CARD)
        quick_row.pack(fill="x", pady=(0, 10))
        tk.Label(
            quick_row,
            text=f"Palabra correcta ({len(chars)} letras):",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 8))

        initial_letters = "".join(ch["letter"] for ch in chars)
        quick_var = tk.StringVar(value=initial_letters)
        quick_entry = tk.Entry(
            quick_row,
            textvariable=quick_var,
            font=("Consolas", 14, "bold"),
            width=max(14, len(chars) + 4),
            bg="#F8FAFC",
            fg=TEXT_PRIMARY,
            relief="solid",
            bd=1,
        )
        quick_entry.pack(side="left")

        only_changed_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            quick_row,
            text="Guardar solo las letras corregidas (desmarcar para guardar todas)",
            variable=only_changed_var,
        ).pack(side="right")

        # Cuadrícula visual con cada carácter 28x28 y su selector A-Z
        grid_container = tk.Frame(frame, bg="#F8FAFC", highlightbackground="#E2E8F0", highlightthickness=1, padx=8, pady=8)
        grid_container.pack(fill="x", pady=(0, 12))

        letter_vars: list[tk.StringVar] = []
        status_labels: list[tk.Label] = []
        dialog_photos: list[ImageTk.PhotoImage] = []
        dialog._photos = dialog_photos  # type: ignore[attr-defined]
        syncing = {"active": False}

        def refresh_badges() -> None:
            for idx, (ch, var, lbl) in enumerate(zip(chars, letter_vars, status_labels)):
                val = var.get().strip().upper()
                if val != ch["letter"]:
                    lbl.config(text=f"Era {ch['letter']} → {val or '?'}", fg=ACCENT_RED)
                else:
                    lbl.config(text=f"Igual ({ch['letter']})", fg=TEXT_MUTED)

        def on_quick_typed(*_args: Any) -> None:
            if syncing["active"]:
                return
            syncing["active"] = True
            cleaned = "".join(c for c in quick_var.get().upper() if c in CLASSES)
            for i, var in enumerate(letter_vars):
                if i < len(cleaned):
                    var.set(cleaned[i])
            refresh_badges()
            syncing["active"] = False

        def on_combo_changed(*_args: Any) -> None:
            if syncing["active"]:
                return
            syncing["active"] = True
            quick_var.set("".join(v.get().strip().upper()[:1] for v in letter_vars))
            refresh_badges()
            syncing["active"] = False

        quick_var.trace_add("write", on_quick_typed)

        cols_per_row = min(8, max(4, len(chars)))
        for idx, ch in enumerate(chars):
            cell = tk.Frame(
                grid_container,
                bg=BG_CARD,
                highlightbackground=BORDER_COLOR,
                highlightthickness=1,
                padx=8,
                pady=6,
            )
            cell.grid(row=idx // cols_per_row, column=idx % cols_per_row, padx=4, pady=4)

            pil_28 = array_to_pil_28x28(ch["array_28x28"]).resize(
                (56, 56), resample=Image.Resampling.NEAREST
            )
            photo = ImageTk.PhotoImage(pil_28)
            dialog_photos.append(photo)

            tk.Label(cell, text=f"#{idx + 1}", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8, "bold")).pack()
            tk.Label(cell, image=photo, bg="#000000", bd=1, relief="solid").pack(pady=(2, 4))

            var = tk.StringVar(value=ch["letter"])
            var.trace_add("write", on_combo_changed)
            letter_vars.append(var)

            ttk.Combobox(
                cell,
                textvariable=var,
                values=CLASSES,
                state="readonly",
                width=4,
                font=("Consolas", 11, "bold"),
            ).pack()

            lbl_st = tk.Label(cell, text=f"Igual ({ch['letter']})", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8))
            lbl_st.pack(pady=(3, 0))
            status_labels.append(lbl_st)

        def save_selected(retrain_after: bool = False) -> None:
            to_save: list[tuple[dict[str, Any], str]] = []
            for idx, (ch, var) in enumerate(zip(chars, letter_vars), start=1):
                true_letter = var.get().strip().upper()
                if true_letter not in CLASSES:
                    messagebox.showwarning(
                        "Letra inválida",
                        f"El carácter #{idx} debe tener una letra válida entre A y Z.",
                        parent=dialog,
                    )
                    return
                if not only_changed_var.get() or true_letter != ch["letter"]:
                    to_save.append((ch, true_letter))

            if not to_save:
                messagebox.showinfo(
                    "Sin cambios",
                    "No modificaste ninguna letra.\n"
                    "Cambiá al menos una letra equivocada o desmarcá «Guardar solo las letras corregidas».",
                    parent=dialog,
                )
                return

            saved_labels = []
            try:
                for ch, true_letter in to_save:
                    save_correction(
                        arr_28x28=ch["array_28x28"],
                        predicted_letter=ch["letter"],
                        true_letter=true_letter,
                        confidence=ch["confidence"],
                        model_type=self.selected_model.get(),
                    )
                    saved_labels.append(f"{ch['letter']}→{true_letter}")
            except Exception as exc:
                messagebox.showerror("Error al guardar correcciones", str(exc), parent=dialog)
                return

            self._refresh_feedback_counter()
            self.status_var.set(
                f"Se guardaron {len(to_save)} ejemplo(s) corregido(s): {', '.join(saved_labels)}."
            )
            dialog.destroy()

            if retrain_after:
                self.start_retraining()

        btn_row = tk.Frame(frame, bg=BG_CARD)
        btn_row.pack(fill="x")

        tk.Button(
            btn_row,
            text="Guardar y reentrenar ahora",
            command=lambda: save_selected(retrain_after=True),
            bg=ACCENT_GREEN,
            fg="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

        tk.Button(
            btn_row,
            text="Solo guardar correcciones",
            command=lambda: save_selected(retrain_after=False),
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))

        tk.Button(
            btn_row,
            text="Cancelar",
            command=dialog.destroy,
            bg="#E2E8F0",
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 10),
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(0, 8))


def run_app() -> None:
    app = LetterRecognizerApp()
    app.mainloop()


if __name__ == "__main__":
    run_app()
