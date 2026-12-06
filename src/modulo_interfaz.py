"""
Módulo 2: Interfaz Gráfica de Escritorio (Tkinter) para Clasificación de Residuos.

Asignatura: Sistemas Inteligentes | Evidencia Integradora (AE1.CD3.11)

Características de arquitectura:
- Completamente independiente de la descarga y entrenamiento (Módulo 1).
- Carga `modelo/CNN_residuos.keras` una sola vez al iniciar la aplicación.
- Soporta entrada por archivo local (JPG/PNG) y captura en vivo desde la cámara nativa del PC (OpenCV).
- Separa el motor de inferencia (`ClasificadorResiduos`) de la interfaz (`InterfazClasificador`),
    reutilizando el mismo método `predecir_desde_pil()` para cualquier fuente de imagen.

NOTA: La interfaz ha sido desarrollada con ayuda del modelo Claude Sonet 5.5
"""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array

# =============================================================================
# 1. CONFIGURACIÓN GLOBAL Y CONTRATO CON EL MÓDULO 1
# =============================================================================
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
DIR_MODELO = RAIZ_PROYECTO / "modelo"
RUTA_MODELO = DIR_MODELO / "CNN_residuos.keras"
RUTA_CLASES = DIR_MODELO / "clases.json"

ALTURA_DEFECTO = 150
ANCHURA_DEFECTO = 150
UMBRAL_DEFECTO = 60.0
CLASES_DEFECTO = ["cardboard", "glass", "metal", "paper", "plastic"]

INFO_CLASES: dict[str, dict[str, str]] = {
    "cardboard": {
        "etiqueta": "Cartón",
        "contenedor": "Contenedor Azul — Papel y Cartón",
        "color_fondo": "#E3F2FD",
        "color_acento": "#1565C0",
        "recomendacion": "Dobla o aplana las cajas secas y limpias antes de depositarlas.",
    },
    "glass": {
        "etiqueta": "Vidrio",
        "contenedor": "Contenedor Verde — Vidrio",
        "color_fondo": "#E8F5E9",
        "color_acento": "#2E7D32",
        "recomendacion": "Retira tapas metálicas o plásticas y enjuaga el envase.",
    },
    "metal": {
        "etiqueta": "Metal",
        "contenedor": "Contenedor Amarillo — Envases y Metales",
        "color_fondo": "#FFF8E1",
        "color_acento": "#B26A00",
        "recomendacion": "Vacía y comprime latas para reducir volumen en el reciclaje.",
    },
    "paper": {
        "etiqueta": "Papel",
        "contenedor": "Contenedor Azul — Papel y Cartón",
        "color_fondo": "#E3F2FD",
        "color_acento": "#1565C0",
        "recomendacion": "Evita mezclar papel sucio con grasa o residuos orgánicos.",
    },
    "plastic": {
        "etiqueta": "Plástico",
        "contenedor": "Contenedor Amarillo — Plásticos y Envases",
        "color_fondo": "#FFF8E1",
        "color_acento": "#B26A00",
        "recomendacion": "Enjuaga, aplasta botellas y separa etiquetas si es posible.",
    },
}

PALETA = {
    "fondo": "#F4F6F8",
    "tarjeta": "#FFFFFF",
    "borde": "#DCE1E7",
    "header": "#1B4332",
    "header_sub": "#D8F3DC",
    "primario": "#2D6A4F",
    "primario_hover": "#1B4332",
    "camara": "#1565C0",
    "camara_hover": "#0D47A1",
    "capturar": "#D97706",
    "capturar_hover": "#B45309",
    "secundario": "#E9ECEF",
    "texto": "#1F2933",
    "texto_suave": "#52606D",
    "alerta_fondo": "#FDECEC",
    "alerta_acento": "#C62828",
    "preview_fondo": "#EEF2F6",
}


# =============================================================================
# 2. MOTOR DE INFERENCIA (DESACOPLADO DE LA INTERFAZ GRÁFICA)
# =============================================================================
class ClasificadorResiduos:
    """Gestiona la carga única del modelo CNN y la clasificación de imágenes PIL."""

    def __init__(self, ruta_modelo: Path = RUTA_MODELO, ruta_clases: Path = RUTA_CLASES) -> None:
        self.ruta_modelo = ruta_modelo
        self.ruta_clases = ruta_clases
        self.clases: list[str] = list(CLASES_DEFECTO)
        self.altura: int = ALTURA_DEFECTO
        self.anchura: int = ANCHURA_DEFECTO
        self.modelo = None

        self._cargar_metadatos()
        self._cargar_modelo()

    def _cargar_metadatos(self) -> None:
        if self.ruta_clases.is_file():
            with open(self.ruta_clases, "r", encoding="utf-8") as archivo:
                datos = json.load(archivo)
            self.clases = datos.get("clases", list(CLASES_DEFECTO))
            self.altura = int(datos.get("altura", ALTURA_DEFECTO))
            self.anchura = int(datos.get("anchura", ANCHURA_DEFECTO))

    def _cargar_modelo(self) -> None:
        if not self.ruta_modelo.is_file():
            raise FileNotFoundError(
                f"No se encontró el modelo entrenado en:\n{self.ruta_modelo}\n\n"
                "Ejecuta primero el Módulo 1 (src/modulo_nube.ipynb) para entrenar y guardar el modelo."
            )
        # Carga única al iniciar para evitar retracing y lentitud en cada predicción
        self.modelo = load_model(self.ruta_modelo)

    def preprocesar_pil(self, imagen_pil: Image.Image) -> np.ndarray:
        """Aplica exactamente el mismo preprocesamiento que el Módulo 1 (RGB, 150x150, 1/255)."""
        imagen_rgb = imagen_pil.convert("RGB")
        imagen_redimensionada = imagen_rgb.resize(
            (self.anchura, self.altura), Image.Resampling.BILINEAR
        )
        arreglo = img_to_array(imagen_redimensionada) / 255.0
        return np.expand_dims(arreglo, axis=0)

    def predecir_desde_pil(
        self, imagen_pil: Image.Image, umbral_confianza: float = UMBRAL_DEFECTO
    ) -> dict[str, Any]:
        """
        Clasifica cualquier imagen `PIL.Image`.
        Punto único de entrada: funciona para archivos locales, cámara de PC o cámara de celular.
        """
        tensor = self.preprocesar_pil(imagen_pil)
        predicciones = self.modelo.predict(tensor, verbose=0)[0]

        indice_max = int(np.argmax(predicciones))
        confianza = float(predicciones[indice_max] * 100.0)
        clase_clave = self.clases[indice_max]
        reconocido = confianza >= umbral_confianza

        probabilidades = {
            clave: float(predicciones[i] * 100.0) for i, clave in enumerate(self.clases)
        }

        return {
            "reconocido": reconocido,
            "clase_clave": clase_clave,
            "confianza": confianza,
            "umbral": umbral_confianza,
            "info": INFO_CLASES.get(clase_clave, {}),
            "probabilidades": probabilidades,
        }

    def predecir_desde_ruta(
        self, ruta_imagen: str | Path, umbral_confianza: float = UMBRAL_DEFECTO
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Abre una imagen desde disco y devuelve la imagen PIL junto con la predicción."""
        with Image.open(ruta_imagen) as img:
            imagen_pil = ImageOps.exif_transpose(img).convert("RGB")
        resultado = self.predecir_desde_pil(imagen_pil, umbral_confianza=umbral_confianza)
        return imagen_pil, resultado


# =============================================================================
# 3. INTERFAZ GRÁFICA DE ESCRITORIO (TKINTER)
# =============================================================================
class InterfazClasificador:
    """Interfaz gráfica limpia y escalable para el clasificador de residuos CNN."""

    PREVIEW_ANCHO = 320
    PREVIEW_ALTO = 320

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Clasificador Inteligente de Residuos (CNN) — AE1.CD3.11")
        self.root.geometry("920x620")
        self.root.minsize(840, 560)
        self.root.configure(bg=PALETA["fondo"])

        self.clasificador: ClasificadorResiduos | None = None
        self.imagen_actual_pil: Image.Image | None = None
        self.origen_actual: str = ""
        self.img_tk_ref: ImageTk.PhotoImage | None = None

        # Estado de cámara web nativa (OpenCV)
        self.camara_activa: bool = False
        self.captura_video: cv2.VideoCapture | None = None
        self.ultimo_frame_bgr: np.ndarray | None = None
        self.id_loop_camara: str | None = None

        self.var_umbral = tk.DoubleVar(value=UMBRAL_DEFECTO)
        self.var_estado_modelo = tk.StringVar(value="Cargando modelo...")
        self.var_archivo = tk.StringVar(value="Ninguna imagen seleccionada")

        self.barras_clase: dict[str, tuple[ttk.Progressbar, tk.Label]] = {}

        self._configurar_estilos()
        self._construir_ui()
        self._inicializar_modelo()

        # Atajos de teclado para captura rápida con cámara y cierre seguro
        self.root.bind("<space>", self._atajo_tomar_foto)
        self.root.bind("<Escape>", self._atajo_cancelar_camara)
        self.root.protocol("WM_DELETE_WINDOW", self._cerrar_aplicacion)

    def _configurar_estilos(self) -> None:
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure(
            "Prob.Horizontal.TProgressbar",
            troughcolor="#E5E9F0",
            background=PALETA["primario"],
            borderwidth=0,
            thickness=14,
        )
        style.configure(
            "ProbMax.Horizontal.TProgressbar",
            troughcolor="#E5E9F0",
            background="#1565C0",
            borderwidth=0,
            thickness=14,
        )

    def _construir_ui(self) -> None:
        # --- Encabezado superior ---
        header = tk.Frame(self.root, bg=PALETA["header"], height=78)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        header_izq = tk.Frame(header, bg=PALETA["header"])
        header_izq.pack(side="left", padx=24, pady=12)

        tk.Label(
            header_izq,
            text="Clasificador Inteligente de Residuos Sólidos",
            font=("Segoe UI", 16, "bold"),
            fg="#FFFFFF",
            bg=PALETA["header"],
        ).pack(anchor="w")

        tk.Label(
            header_izq,
            text="Red Neuronal Convolucional (CNN)  •  Cartón, Vidrio, Metal, Papel y Plástico",
            font=("Segoe UI", 9),
            fg=PALETA["header_sub"],
            bg=PALETA["header"],
        ).pack(anchor="w", pady=(2, 0))

        self.lbl_badge_modelo = tk.Label(
            header,
            textvariable=self.var_estado_modelo,
            font=("Segoe UI", 9, "bold"),
            fg="#FFFFFF",
            bg="#2D6A4F",
            padx=12,
            pady=5,
        )
        self.lbl_badge_modelo.pack(side="right", padx=24)

        # --- Contenedor principal (2 columnas) ---
        contenedor = tk.Frame(self.root, bg=PALETA["fondo"])
        contenedor.pack(fill="both", expand=True, padx=22, pady=18)
        contenedor.columnconfigure(0, weight=5, uniform="col")
        contenedor.columnconfigure(1, weight=6, uniform="col")
        contenedor.rowconfigure(0, weight=1)

        # === COLUMNA IZQUIERDA: Vista previa y controles ===
        card_izq = tk.Frame(
            contenedor,
            bg=PALETA["tarjeta"],
            highlightbackground=PALETA["borde"],
            highlightthickness=1,
        )
        card_izq.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        tk.Label(
            card_izq,
            text="Imagen de entrada",
            font=("Segoe UI", 11, "bold"),
            fg=PALETA["texto"],
            bg=PALETA["tarjeta"],
        ).pack(anchor="w", padx=18, pady=(14, 8))

        # Marco de vista previa
        frame_preview = tk.Frame(
            card_izq,
            bg=PALETA["preview_fondo"],
            width=self.PREVIEW_ANCHO,
            height=self.PREVIEW_ALTO,
            highlightbackground=PALETA["borde"],
            highlightthickness=1,
        )
        frame_preview.pack(padx=18, pady=(0, 10))
        frame_preview.pack_propagate(False)

        self.lbl_preview = tk.Label(
            frame_preview,
            text="Selecciona una imagen (JPG/PNG)\no captura con la cámara del PC\npara clasificar",
            font=("Segoe UI", 10),
            fg=PALETA["texto_suave"],
            bg=PALETA["preview_fondo"],
            justify="center",
        )
        self.lbl_preview.pack(fill="both", expand=True)

        tk.Label(
            card_izq,
            textvariable=self.var_archivo,
            font=("Segoe UI", 8),
            fg=PALETA["texto_suave"],
            bg=PALETA["tarjeta"],
            wraplength=330,
        ).pack(padx=18, pady=(0, 10))

        # Botones de acción (entrada por archivo o cámara nativa del PC)
        frame_botones = tk.Frame(card_izq, bg=PALETA["tarjeta"])
        frame_botones.pack(fill="x", padx=18, pady=(0, 8))

        self.btn_seleccionar = tk.Button(
            frame_botones,
            text="Seleccionar imagen",
            command=self._seleccionar_imagen,
            font=("Segoe UI", 9, "bold"),
            bg=PALETA["primario"],
            fg="#FFFFFF",
            activebackground=PALETA["primario_hover"],
            activeforeground="#FFFFFF",
            relief="flat",
            cursor="hand2",
            padx=10,
            pady=8,
        )
        self.btn_seleccionar.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.btn_camara = tk.Button(
            frame_botones,
            text="Capturar con cámara",
            command=self._alternar_o_tomar_foto,
            font=("Segoe UI", 9, "bold"),
            bg=PALETA["camara"],
            fg="#FFFFFF",
            activebackground=PALETA["camara_hover"],
            activeforeground="#FFFFFF",
            relief="flat",
            cursor="hand2",
            padx=10,
            pady=8,
        )
        self.btn_camara.pack(side="right", fill="x", expand=True, padx=(6, 0))

        self.btn_limpiar = tk.Button(
            card_izq,
            text="Limpiar",
            command=self._accion_secundaria,
            font=("Segoe UI", 9),
            bg=PALETA["secundario"],
            fg=PALETA["texto"],
            activebackground="#DEE2E6",
            relief="flat",
            cursor="hand2",
            padx=12,
            pady=6,
        )
        self.btn_limpiar.pack(fill="x", padx=18, pady=(0, 10))

        # Control de umbral de confianza (útil para demostrar rechazo de clases no entrenadas)
        frame_umbral = tk.Frame(card_izq, bg=PALETA["tarjeta"])
        frame_umbral.pack(fill="x", padx=18, pady=(4, 14))

        tk.Label(
            frame_umbral,
            text="Umbral de confianza (%):",
            font=("Segoe UI", 9),
            fg=PALETA["texto_suave"],
            bg=PALETA["tarjeta"],
        ).pack(side="left")

        spin_umbral = ttk.Spinbox(
            frame_umbral,
            from_=40.0,
            to=95.0,
            increment=5.0,
            textvariable=self.var_umbral,
            width=6,
            command=self._revaluar_con_nuevo_umbral,
        )
        spin_umbral.pack(side="right")
        spin_umbral.bind("<Return>", lambda _e: self._revaluar_con_nuevo_umbral())

        # === COLUMNA DERECHA: Diagnóstico y probabilidades ===
        col_der = tk.Frame(contenedor, bg=PALETA["fondo"])
        col_der.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        col_der.rowconfigure(0, weight=5)
        col_der.rowconfigure(1, weight=6)
        col_der.columnconfigure(0, weight=1)

        # Tarjeta de resultado principal
        self.card_resultado = tk.Frame(
            col_der,
            bg=PALETA["tarjeta"],
            highlightbackground=PALETA["borde"],
            highlightthickness=1,
        )
        self.card_resultado.grid(row=0, column=0, sticky="nsew", pady=(0, 12))

        tk.Label(
            self.card_resultado,
            text="Resultado de la clasificación",
            font=("Segoe UI", 11, "bold"),
            fg=PALETA["texto"],
            bg=PALETA["tarjeta"],
        ).pack(anchor="w", padx=18, pady=(14, 6))

        self.lbl_material = tk.Label(
            self.card_resultado,
            text="En espera de imagen...",
            font=("Segoe UI", 18, "bold"),
            fg=PALETA["texto_suave"],
            bg=PALETA["tarjeta"],
        )
        self.lbl_material.pack(anchor="w", padx=18)

        self.lbl_confianza = tk.Label(
            self.card_resultado,
            text="Confianza: --",
            font=("Segoe UI", 10),
            fg=PALETA["texto_suave"],
            bg=PALETA["tarjeta"],
        )
        self.lbl_confianza.pack(anchor="w", padx=18, pady=(2, 10))

        self.frame_contenedor = tk.Frame(
            self.card_resultado,
            bg=PALETA["preview_fondo"],
            padx=12,
            pady=10,
        )
        self.frame_contenedor.pack(fill="x", padx=18, pady=(0, 14))

        self.lbl_contenedor = tk.Label(
            self.frame_contenedor,
            text="Destino de reciclaje: pendiente",
            font=("Segoe UI", 10, "bold"),
            fg=PALETA["texto"],
            bg=PALETA["preview_fondo"],
            anchor="w",
        )
        self.lbl_contenedor.pack(fill="x")

        self.lbl_recomendacion = tk.Label(
            self.frame_contenedor,
            text="Carga una fotografía de residuo para obtener la recomendación de separación.",
            font=("Segoe UI", 9),
            fg=PALETA["texto_suave"],
            bg=PALETA["preview_fondo"],
            anchor="w",
            justify="left",
            wraplength=400,
        )
        self.lbl_recomendacion.pack(fill="x", pady=(3, 0))

        # Tarjeta de desglose de probabilidades
        card_probs = tk.Frame(
            col_der,
            bg=PALETA["tarjeta"],
            highlightbackground=PALETA["borde"],
            highlightthickness=1,
        )
        card_probs.grid(row=1, column=0, sticky="nsew")

        tk.Label(
            card_probs,
            text="Desglose de probabilidades por clase",
            font=("Segoe UI", 11, "bold"),
            fg=PALETA["texto"],
            bg=PALETA["tarjeta"],
        ).pack(anchor="w", padx=18, pady=(14, 10))

        frame_lista = tk.Frame(card_probs, bg=PALETA["tarjeta"])
        frame_lista.pack(fill="both", expand=True, padx=18, pady=(0, 14))

        for clave in CLASES_DEFECTO:
            fila = tk.Frame(frame_lista, bg=PALETA["tarjeta"])
            fila.pack(fill="x", pady=5)

            etiqueta = INFO_CLASES[clave]["etiqueta"]
            tk.Label(
                fila,
                text=etiqueta,
                font=("Segoe UI", 9, "bold"),
                fg=PALETA["texto"],
                bg=PALETA["tarjeta"],
                width=10,
                anchor="w",
            ).pack(side="left")

            barra = ttk.Progressbar(
                fila,
                orient="horizontal",
                mode="determinate",
                maximum=100.0,
                style="Prob.Horizontal.TProgressbar",
            )
            barra.pack(side="left", fill="x", expand=True, padx=(6, 10))

            lbl_pct = tk.Label(
                fila,
                text="0.0%",
                font=("Segoe UI", 9),
                fg=PALETA["texto_suave"],
                bg=PALETA["tarjeta"],
                width=7,
                anchor="e",
            )
            lbl_pct.pack(side="right")

            self.barras_clase[clave] = (barra, lbl_pct)

    def _inicializar_modelo(self) -> None:
        try:
            self.clasificador = ClasificadorResiduos()
            self.var_estado_modelo.set("Modelo CNN listo")
            self.lbl_badge_modelo.config(bg="#2D6A4F")
        except FileNotFoundError as err:
            self.clasificador = None
            self.var_estado_modelo.set("Modelo no encontrado")
            self.lbl_badge_modelo.config(bg=PALETA["alerta_acento"])
            self.btn_seleccionar.config(state="disabled")
            self.btn_camara.config(state="disabled")
            messagebox.showwarning("Modelo no encontrado", str(err))
        except Exception as err:
            self.clasificador = None
            self.var_estado_modelo.set("Error al cargar modelo")
            self.lbl_badge_modelo.config(bg=PALETA["alerta_acento"])
            self.btn_seleccionar.config(state="disabled")
            self.btn_camara.config(state="disabled")
            messagebox.showerror("Error al cargar el modelo", f"Detalle técnico:\n{err}")

    def _seleccionar_imagen(self) -> None:
        if self.clasificador is None:
            return
        if self.camara_activa:
            self._detener_camara(restaurar_texto=False)

        ruta = filedialog.askopenfilename(
            title="Seleccionar imagen de residuo",
            filetypes=[
                ("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("Todos los archivos", "*.*"),
            ],
        )
        if not ruta:
            return

        try:
            with Image.open(ruta) as img:
                imagen_pil = ImageOps.exif_transpose(img).convert("RGB")
            self._procesar_imagen_pil(imagen_pil, origen=Path(ruta).name)
        except Exception as err:
            messagebox.showerror("Error al abrir imagen", f"No se pudo leer el archivo:\n{err}")

    # -------------------------------------------------------------------------
    # Lógica de cámara web nativa del PC (OpenCV)
    # -------------------------------------------------------------------------
    def _alternar_o_tomar_foto(self) -> None:
        if self.clasificador is None:
            return
        if not self.camara_activa:
            self._iniciar_camara()
        else:
            self._capturar_frame_y_clasificar()

    def _iniciar_camara(self) -> None:
        # En Windows, CAP_DSHOW suele abrir y liberar la webcam nativa más rápido
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            cap.release()
            messagebox.showerror(
                "Cámara no disponible",
                "No se pudo acceder a la cámara del PC.\n"
                "Verifica que esté conectada y que ninguna otra aplicación la esté usando.",
            )
            return

        self.captura_video = cap
        self.camara_activa = True
        self.ultimo_frame_bgr = None

        self.btn_camara.config(
            text="Tomar foto y clasificar",
            bg=PALETA["capturar"],
            activebackground=PALETA["capturar_hover"],
        )
        self.btn_limpiar.config(text="Cancelar cámara")
        self.var_archivo.set("Cámara activa — centra el residuo en el cuadro verde (Espacio: capturar)")
        self._actualizar_frame_camara()

    def _recortar_cuadro_central(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """Calcula el recorte cuadrado central (1:1) compatible con la entrada 150x150 de la CNN."""
        alto, ancho = frame_bgr.shape[:2]
        lado = min(alto, ancho)
        x0 = (ancho - lado) // 2
        y0 = (alto - lado) // 2
        recorte = frame_bgr[y0 : y0 + lado, x0 : x0 + lado]
        return recorte, (x0, y0, x0 + lado, y0 + lado)

    def _actualizar_frame_camara(self) -> None:
        if not self.camara_activa or self.captura_video is None:
            return

        ok, frame = self.captura_video.read()
        if ok and frame is not None:
            # Efecto espejo para encuadrar objetos de forma natural frente a la laptop/PC
            frame = cv2.flip(frame, 1)
            self.ultimo_frame_bgr = frame

            vista = frame.copy()
            _, (x0, y0, x1, y1) = self._recortar_cuadro_central(vista)
            cv2.rectangle(vista, (x0, y0), (x1, y1), (0, 220, 90), 3)

            vista_rgb = cv2.cvtColor(vista, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(vista_rgb)
            img_vista = ImageOps.contain(
                img_pil,
                (self.PREVIEW_ANCHO - 12, self.PREVIEW_ALTO - 12),
                Image.Resampling.BILINEAR,
            )
            self.img_tk_ref = ImageTk.PhotoImage(img_vista)
            self.lbl_preview.config(image=self.img_tk_ref, text="")

        self.id_loop_camara = self.root.after(30, self._actualizar_frame_camara)

    def _capturar_frame_y_clasificar(self) -> None:
        if self.ultimo_frame_bgr is None:
            return

        recorte_bgr, _ = self._recortar_cuadro_central(self.ultimo_frame_bgr)
        recorte_rgb = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB)
        imagen_pil = Image.fromarray(recorte_rgb)

        self._detener_camara(restaurar_texto=False)
        self._procesar_imagen_pil(imagen_pil, origen="Captura de cámara (PC)")

    def _detener_camara(self, restaurar_texto: bool = True) -> None:
        self.camara_activa = False
        if self.id_loop_camara is not None:
            self.root.after_cancel(self.id_loop_camara)
            self.id_loop_camara = None

        if self.captura_video is not None:
            self.captura_video.release()
            self.captura_video = None

        self.ultimo_frame_bgr = None
        self.btn_camara.config(
            text="Capturar con cámara",
            bg=PALETA["camara"],
            activebackground=PALETA["camara_hover"],
        )
        self.btn_limpiar.config(text="Limpiar")

        if restaurar_texto:
            if self.imagen_actual_pil is not None:
                img_vista = ImageOps.contain(
                    self.imagen_actual_pil,
                    (self.PREVIEW_ANCHO - 12, self.PREVIEW_ALTO - 12),
                    Image.Resampling.LANCZOS,
                )
                self.img_tk_ref = ImageTk.PhotoImage(img_vista)
                self.lbl_preview.config(image=self.img_tk_ref, text="")
                self.var_archivo.set(f"Origen: {self.origen_actual}")
            else:
                self.img_tk_ref = None
                self.lbl_preview.config(
                    image="",
                    text="Selecciona una imagen (JPG/PNG)\no captura con la cámara del PC\npara clasificar",
                )
                self.var_archivo.set("Ninguna imagen seleccionada")

    def _accion_secundaria(self) -> None:
        if self.camara_activa:
            self._detener_camara(restaurar_texto=True)
        else:
            self._limpiar_vista()

    def _atajo_tomar_foto(self, _event: tk.Event) -> None:
        if self.camara_activa:
            self._capturar_frame_y_clasificar()

    def _atajo_cancelar_camara(self, _event: tk.Event) -> None:
        if self.camara_activa:
            self._detener_camara(restaurar_texto=True)

    def _cerrar_aplicacion(self) -> None:
        if self.camara_activa:
            self._detener_camara(restaurar_texto=False)
        self.root.destroy()

    def _procesar_imagen_pil(self, imagen_pil: Image.Image, origen: str = "Imagen") -> None:
        """
        Punto central de actualización de la interfaz.
        Si en el futuro se integra cámara web (OpenCV) o cámara de celular,
        basta convertir el frame a PIL.Image y llamar a este método.
        """
        if self.clasificador is None:
            return

        self.imagen_actual_pil = imagen_pil
        self.origen_actual = origen
        self.var_archivo.set(f"Origen: {origen}")

        # Vista previa proporcional (sin deformar la imagen)
        img_vista = ImageOps.contain(
            imagen_pil,
            (self.PREVIEW_ANCHO - 12, self.PREVIEW_ALTO - 12),
            Image.Resampling.LANCZOS,
        )
        self.img_tk_ref = ImageTk.PhotoImage(img_vista)
        self.lbl_preview.config(image=self.img_tk_ref, text="")

        umbral = self._obtener_umbral_seguro()
        resultado = self.clasificador.predecir_desde_pil(imagen_pil, umbral_confianza=umbral)
        self._mostrar_resultado(resultado)

    def _obtener_umbral_seguro(self) -> float:
        try:
            valor = float(self.var_umbral.get())
            return max(0.0, min(100.0, valor))
        except (tk.TclError, ValueError):
            self.var_umbral.set(UMBRAL_DEFECTO)
            return UMBRAL_DEFECTO

    def _revaluar_con_nuevo_umbral(self) -> None:
        if self.imagen_actual_pil is not None and self.clasificador is not None:
            umbral = self._obtener_umbral_seguro()
            resultado = self.clasificador.predecir_desde_pil(
                self.imagen_actual_pil, umbral_confianza=umbral
            )
            self._mostrar_resultado(resultado)

    def _mostrar_resultado(self, resultado: dict[str, Any]) -> None:
        confianza = resultado["confianza"]
        umbral = resultado["umbral"]
        probs = resultado["probabilidades"]
        clase_clave = resultado["clase_clave"]

        if resultado["reconocido"]:
            info = resultado["info"]
            etiqueta = info.get("etiqueta", clase_clave)
            contenedor = info.get("contenedor", "Sin contenedor asignado")
            recomendacion = info.get("recomendacion", "")
            color_fondo = info.get("color_fondo", PALETA["preview_fondo"])
            color_acento = info.get("color_acento", PALETA["primario"])

            self.lbl_material.config(text=f"Material: {etiqueta}", fg=color_acento)
            self.lbl_confianza.config(
                text=f"Confianza: {confianza:.2f}%  (umbral mínimo: {umbral:.0f}%)",
                fg=PALETA["texto"],
            )
            self.frame_contenedor.config(bg=color_fondo)
            self.lbl_contenedor.config(text=contenedor, fg=color_acento, bg=color_fondo)
            self.lbl_recomendacion.config(
                text=recomendacion, fg=PALETA["texto"], bg=color_fondo
            )
        else:
            self.lbl_material.config(
                text="Objeto NO reconocido", fg=PALETA["alerta_acento"]
            )
            self.lbl_confianza.config(
                text=f"Confianza máxima: {confianza:.2f}%  (< umbral de {umbral:.0f}%)",
                fg=PALETA["alerta_acento"],
            )
            self.frame_contenedor.config(bg=PALETA["alerta_fondo"])
            self.lbl_contenedor.config(
                text="Fuera de las clases entrenadas",
                fg=PALETA["alerta_acento"],
                bg=PALETA["alerta_fondo"],
            )
            self.lbl_recomendacion.config(
                text=(
                    "La imagen no coincide con suficiente certeza con Cartón, Vidrio, "
                    "Metal, Papel o Plástico. Verifica iluminación o encuadre."
                ),
                fg=PALETA["texto"],
                bg=PALETA["alerta_fondo"],
            )

        # Actualizar barras de probabilidad
        for clave, (barra, lbl_pct) in self.barras_clase.items():
            valor = probs.get(clave, 0.0)
            barra["value"] = valor
            estilo = (
                "ProbMax.Horizontal.TProgressbar"
                if clave == clase_clave and resultado["reconocido"]
                else "Prob.Horizontal.TProgressbar"
            )
            barra.configure(style=estilo)
            lbl_pct.config(
                text=f"{valor:5.1f}%",
                font=("Segoe UI", 9, "bold" if clave == clase_clave else "normal"),
                fg=PALETA["texto"] if clave == clase_clave else PALETA["texto_suave"],
            )

    def _limpiar_vista(self) -> None:
        self.imagen_actual_pil = None
        self.origen_actual = ""
        self.img_tk_ref = None

        self.var_archivo.set("Ninguna imagen seleccionada")
        self.lbl_preview.config(
            image="",
            text="Selecciona una imagen (JPG/PNG)\no captura con la cámara del PC\npara clasificar",
        )
        self.lbl_material.config(text="En espera de imagen...", fg=PALETA["texto_suave"])
        self.lbl_confianza.config(text="Confianza: --", fg=PALETA["texto_suave"])
        self.frame_contenedor.config(bg=PALETA["preview_fondo"])
        self.lbl_contenedor.config(
            text="Destino de reciclaje: pendiente",
            fg=PALETA["texto"],
            bg=PALETA["preview_fondo"],
        )
        self.lbl_recomendacion.config(
            text="Carga una fotografía de residuo para obtener la recomendación de separación.",
            fg=PALETA["texto_suave"],
            bg=PALETA["preview_fondo"],
        )

        for barra, lbl_pct in self.barras_clase.values():
            barra["value"] = 0.0
            barra.configure(style="Prob.Horizontal.TProgressbar")
            lbl_pct.config(text="0.0%", font=("Segoe UI", 9), fg=PALETA["texto_suave"])


def main() -> None:
    ventana = tk.Tk()
    InterfazClasificador(ventana)
    ventana.mainloop()


if __name__ == "__main__":
    main()
