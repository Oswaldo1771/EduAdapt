import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.cnn_model import (
    EduAdaptCNN,
    MNIST_MEAN,
    MNIST_STD,
    preprocesar_imagen_propia,
)
from src.tutor_env import TutorEstudiantesEnv

st.set_page_config(
    page_title="EduAdapt | Detección Temprana y Tutoría Adaptativa",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paleta institucional unificada
COLOR_BG = "#F4F3EF"
COLOR_SIDEBAR = "#EAE8E1"
COLOR_CARD = "#FFFFFF"
COLOR_BORDER = "#D4D0C5"
COLOR_INK = "#1C1F24"
COLOR_MUTED = "#4E5661"
COLOR_NAVY = "#1B365D"
COLOR_SLATE = "#6C7787"
COLOR_ALERT = "#9A342D"
COLOR_OK = "#235946"

st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:wght@600;700&display=swap');

        /* Forzar tema claro consistente incluso si el navegador está en modo oscuro */
        html, body, [data-testid="stAppViewContainer"], .stApp {{
            background-color: {COLOR_BG} !important;
            color: {COLOR_INK} !important;
            font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        header[data-testid="stHeader"] {{
            background-color: {COLOR_BG} !important;
            border-bottom: 1px solid {COLOR_BORDER};
        }}
        .stDeployButton {{ display: none; }}

        .block-container {{
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }}

        /* Textos generales de Streamlit en oscuro */
        p, span, label, div, h1, h2, h3, h4 {{
            color: {COLOR_INK};
        }}

        /* Barra lateral clara */
        section[data-testid="stSidebar"] {{
            background-color: {COLOR_SIDEBAR} !important;
            border-right: 1px solid {COLOR_BORDER};
        }}
        section[data-testid="stSidebar"] * {{
            color: {COLOR_INK} !important;
        }}
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] [data-baseweb="select"] > div {{
            background-color: {COLOR_CARD} !important;
            border-color: {COLOR_BORDER} !important;
        }}

        /* Encabezado editorial */
        .masthead {{
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            border-bottom: 2px solid {COLOR_NAVY};
            padding-bottom: 0.9rem;
            margin-bottom: 1.5rem;
        }}
        .masthead-title {{
            font-family: 'Source Serif 4', Georgia, serif;
            font-size: 2.15rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {COLOR_INK} !important;
            margin: 0;
            line-height: 1.1;
        }}
        .masthead-sub {{
            font-size: 0.94rem;
            color: {COLOR_MUTED} !important;
            margin-top: 0.3rem;
        }}
        .masthead-meta {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {COLOR_MUTED} !important;
            text-align: right;
            line-height: 1.45;
        }}

        /* Tarjetas blancas con contraste alto garantizado */
        .panel-card {{
            background-color: {COLOR_CARD} !important;
            border: 1px solid {COLOR_BORDER};
            border-radius: 4px;
            padding: 1.25rem 1.45rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 2px rgba(28, 31, 36, 0.04);
        }}
        .panel-label {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {COLOR_MUTED} !important;
            margin-bottom: 0.45rem;
        }}
        .panel-value {{
            font-family: 'Source Serif 4', Georgia, serif;
            font-size: 2.15rem;
            font-weight: 700;
            color: {COLOR_INK} !important;
            line-height: 1.15;
            margin-bottom: 0.35rem;
        }}
        .panel-note {{
            font-size: 0.9rem;
            color: {COLOR_MUTED} !important;
            line-height: 1.5;
        }}
        .panel-note strong {{
            color: {COLOR_INK} !important;
        }}

        /* Etiquetas de estado */
        .status-tag {{
            display: inline-block;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.74rem;
            font-weight: 500;
            letter-spacing: 0.04em;
            padding: 0.24rem 0.6rem;
            border-radius: 2px;
            margin-top: 0.45rem;
        }}
        .status-risk {{
            background-color: #F6E6E4 !important;
            color: {COLOR_ALERT} !important;
            border: 1px solid #DFB7B3;
        }}
        .status-ok {{
            background-color: #E5EFEA !important;
            color: {COLOR_OK} !important;
            border: 1px solid #B8D3C7;
        }}

        /* Bloques de dictamen y recomendación */
        .callout-box {{
            background-color: {COLOR_CARD} !important;
            border: 1px solid {COLOR_BORDER};
            border-left: 4px solid {COLOR_NAVY};
            padding: 1rem 1.2rem;
            border-radius: 3px;
            font-size: 0.92rem;
            line-height: 1.55;
            color: {COLOR_INK} !important;
            margin-top: 0.4rem;
            margin-bottom: 1rem;
        }}
        .callout-box strong {{
            color: {COLOR_INK} !important;
        }}
        .callout-risk {{
            border-left-color: {COLOR_ALERT};
        }}
        .callout-ok {{
            border-left-color: {COLOR_OK};
        }}

        /* Barra de probabilidad */
        .prob-track {{
            width: 100%;
            height: 8px;
            background-color: #E5E2D9;
            border-radius: 2px;
            overflow: hidden;
            margin: 0.75rem 0 0.45rem 0;
        }}
        .prob-fill {{
            height: 100%;
            border-radius: 2px;
        }}

        /* Pestañas */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 2rem;
            border-bottom: 1px solid {COLOR_BORDER};
            margin-bottom: 1rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            font-family: 'IBM Plex Sans', sans-serif;
            font-size: 0.92rem;
            font-weight: 500;
            color: {COLOR_MUTED} !important;
            padding-top: 0.55rem;
            padding-bottom: 0.65rem;
            background: transparent !important;
        }}
        .stTabs [aria-selected="true"] {{
            color: {COLOR_NAVY} !important;
            font-weight: 600 !important;
            border-bottom: 2px solid {COLOR_NAVY} !important;
        }}

        /* Secciones de barra lateral */
        .sidebar-section {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.71rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {COLOR_MUTED} !important;
            border-bottom: 1px solid {COLOR_BORDER};
            padding-bottom: 0.3rem;
            margin-top: 1.15rem;
            margin-bottom: 0.75rem;
        }}

        /* Enunciado del ejercicio */
        .exercise-prompt {{
            font-family: 'Source Serif 4', Georgia, serif;
            font-size: 1.4rem;
            font-weight: 600;
            color: {COLOR_INK} !important;
            background-color: {COLOR_CARD} !important;
            border: 1px solid {COLOR_BORDER};
            border-left: 4px solid {COLOR_NAVY};
            padding: 1.1rem 1.4rem;
            border-radius: 3px;
            margin: 0.6rem 0 1rem 0;
        }}

        /* Botones sobrios */
        .stButton > button {{
            background-color: {COLOR_NAVY} !important;
            color: #FFFFFF !important;
            border: none;
            border-radius: 3px;
            padding: 0.5rem 1.1rem;
            font-weight: 500;
        }}
        .stButton > button:hover {{
            background-color: #142947 !important;
            color: #FFFFFF !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

PERFILES_CLUSTER = {
    0: {
        "nombre": "Perfil reservado con baja dedicación de estudio",
        "descripcion": (
            "Tiempo de estudio bajo, tiempo libre moderado, pocas faltas y baja frecuencia "
            "de salidas. Refleja hábitos tranquilos pero insuficientes en dedicación académica."
        ),
        "estrategia": (
            "Implementar técnicas de estudio estructuradas y sesiones cortas con metas "
            "verificables para elevar el aprovechamiento."
        ),
    },
    1: {
        "nombre": "Perfil social con dispersión de tiempo",
        "descripcion": (
            "Tiempo de estudio bajo acompañado de amplio tiempo libre, ausencias recurrentes "
            "y alta frecuencia de salidas."
        ),
        "estrategia": (
            "Dar seguimiento semanal a la asistencia y proporcionar herramientas de gestión "
            "del tiempo con compromisos concretos."
        ),
    },
    2: {
        "nombre": "Perfil constante de alto desempeño",
        "descripcion": (
            "Tiempo de estudio elevado, tiempo libre equilibrado, ausentismo bajo y salidas "
            "moderadas."
        ),
        "estrategia": (
            "Sostener la motivación mediante ejercicios de mayor complejidad, incentivos "
            "académicos y retos progresivos."
        ),
    },
    3: {
        "nombre": "Perfil en riesgo crítico por ausentismo",
        "descripcion": (
            "Tiempo de estudio bajo y salidas frecuentes, con una acumulación severa de "
            "inasistencias."
        ),
        "estrategia": (
            "Intervención prioritaria: asignar un responsable académico para identificar las "
            "causas de las faltas y establecer un plan de regularización."
        ),
    },
}

NIVELES_TEXTO = {0: "Bajo", 1: "Medio", 2: "Alto"}
DIFICULTADES_TEXTO = {0: "Fácil", 1: "Medio", 2: "Difícil"}

BANCO_EJERCICIOS = {
    0: [
        {"enunciado": "Resuelve la operación: 3 + 4", "respuesta": 7},
        {"enunciado": "Resuelve la operación: 9 - 5", "respuesta": 4},
        {"enunciado": "Resuelve la operación: 2 + 1", "respuesta": 3},
    ],
    1: [
        {"enunciado": "Calcula el resultado de: (12 / 3) + 2", "respuesta": 6},
        {"enunciado": "Calcula el resultado de: 3 * 5 - 7", "respuesta": 8},
        {"enunciado": "Determina el valor de x en la ecuación: 2x = 10", "respuesta": 5},
    ],
    2: [
        {"enunciado": "Determina el valor de x en la ecuación: 3x - 4 = 23", "respuesta": 9},
        {"enunciado": "Calcula el resultado de: raíz(49) - 5", "respuesta": 2},
        {"enunciado": "Dada f(x) = x² - 3x, calcula f(3)", "respuesta": 0},
    ],
}

VALORES_BASE_ESTUDIANTE = {
    "school": "GP",
    "sex": "F",
    "age": 17,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": 2,
    "Fedu": 2,
    "Mjob": "other",
    "Fjob": "other",
    "reason": "course",
    "guardian": "mother",
    "traveltime": 1,
    "studytime": 2,
    "failures": 0,
    "schoolsup": "no",
    "famsup": "yes",
    "paid": "no",
    "activities": "yes",
    "nursery": "yes",
    "higher": "yes",
    "internet": "yes",
    "romantic": "no",
    "famrel": 4,
    "freetime": 3,
    "goout": 3,
    "Dalc": 1,
    "Walc": 2,
    "health": 3,
    "absences": 4,
    "G1": 11,
    "G2": 11,
}


def codificar_estado_rl(nivel: int, ultima_dificultad):
    if ultima_dificultad is None:
        return 0
    if nivel == 0:
        return ultima_dificultad + 1
    elif nivel == 1:
        return ultima_dificultad + 4
    return ultima_dificultad + 7


def estilizar_eje(ax):
    ax.set_facecolor(COLOR_CARD)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLOR_BORDER)
    ax.spines["bottom"].set_color(COLOR_BORDER)
    ax.tick_params(colors=COLOR_MUTED, labelsize=9)
    ax.xaxis.label.set_color(COLOR_INK)
    ax.yaxis.label.set_color(COLOR_INK)
    ax.title.set_color(COLOR_INK)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, color=COLOR_BORDER, alpha=0.85)


@st.cache_resource
def cargar_modelos():
    modelo_sup_con_g = joblib.load(MODELS_DIR / "mejor_modelo_supervisado_con_g.joblib")
    modelo_sup_sin_g = joblib.load(MODELS_DIR / "mejor_modelo_supervisado_sin_g.joblib")
    scaler_unsup = joblib.load(MODELS_DIR / "scaler_no_supervisado.joblib")
    kmeans_model = joblib.load(MODELS_DIR / "kmeans_model.joblib")
    q_table = np.load(MODELS_DIR / "q_table_tutor.npy")

    cnn = EduAdaptCNN()
    state_dict = torch.load(
        MODELS_DIR / "cnn_mnist.pt", map_location="cpu", weights_only=True
    )
    cnn.load_state_dict(state_dict)
    cnn.eval()

    return {
        "sup_con_g": modelo_sup_con_g,
        "sup_sin_g": modelo_sup_sin_g,
        "scaler_unsup": scaler_unsup,
        "kmeans": kmeans_model,
        "q_table": q_table,
        "cnn": cnn,
    }


def preprocesar_centrado_pil(img_pil: Image.Image):
    img = img_pil.convert("L")
    arr = np.array(img)

    if arr.mean() > 127:
        arr = 255 - arr

    arr = np.where(arr > 40, arr, 0).astype(np.uint8)
    coords = np.argwhere(arr > 0)

    if len(coords) > 0:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        recorte = Image.fromarray(arr[y0:y1, x0:x1])
        recorte.thumbnail((20, 20), Image.Resampling.LANCZOS)
        lienzo = Image.new("L", (28, 28), 0)
        offset = ((28 - recorte.width) // 2, (28 - recorte.height) // 2)
        lienzo.paste(recorte, offset)
    else:
        lienzo = img.resize((28, 28))

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])
    tensor = eval_transform(lienzo).unsqueeze(0)
    return tensor, lienzo


def predecir_digito(cnn_model, img_pil: Image.Image, usar_centrado: bool = True):
    if usar_centrado:
        tensor, vista_28 = preprocesar_centrado_pil(img_pil)
    else:
        tensor = preprocesar_imagen_propia(img_pil)
        vista_28 = img_pil.convert("L").resize((28, 28))

    with torch.no_grad():
        logits = cnn_model(tensor)
        probs = torch.softmax(logits, dim=1).numpy()[0]

    pred = int(np.argmax(probs))
    return pred, probs, vista_28


def generar_digito_sintetico(digito: int) -> Image.Image:
    """Genera una imagen de ejemplo con trazo blanco sobre fondo negro para pruebas rápidas."""
    img = Image.new("L", (140, 140), 0)
    draw = ImageDraw.Draw(img)
    trazos = {
        0: [((45, 25), (95, 25)), ((95, 25), (95, 115)), ((95, 115), (45, 115)), ((45, 115), (45, 25))],
        1: [((55, 40), (72, 25)), ((72, 25), (72, 115)), ((50, 115), (92, 115))],
        2: [((42, 42), (65, 25)), ((65, 25), (95, 42)), ((95, 42), (42, 115)), ((42, 115), (98, 115))],
        3: [((45, 28), (92, 28)), ((92, 28), (65, 68)), ((65, 68), (95, 95)), ((95, 95), (45, 115))],
        4: [((82, 25), (38, 82)), ((38, 82), (102, 82)), ((82, 25), (82, 115))],
        5: [((95, 25), (45, 25)), ((45, 25), (45, 65)), ((45, 65), (92, 72)), ((92, 72), (88, 112)), ((88, 112), (42, 115))],
        6: [((88, 28), (48, 55)), ((48, 55), (45, 112)), ((45, 112), (92, 112)), ((92, 112), (92, 74)), ((92, 74), (46, 74))],
        7: [((40, 26), (98, 26)), ((98, 26), (58, 115))],
        8: [((48, 25), (92, 25)), ((92, 25), (48, 115)), ((48, 115), (92, 115)), ((92, 115), (48, 25))],
        9: [((92, 68), (46, 68)), ((46, 68), (46, 26)), ((46, 26), (92, 26)), ((92, 26), (92, 115)), ((92, 115), (52, 115))],
    }
    for p1, p2 in trazos.get(digito, []):
        draw.line([p1, p2], fill=255, width=11)
    return img


def simular_episodio_rl(q_table=None, max_pasos: int = 30, seed: int = 42):
    env = TutorEstudiantesEnv(max_pasos=max_pasos)
    obs, info = env.reset(seed=seed)

    recompensa_acum = 0.0
    historial_recompensa = []
    historial_nivel = [info["nivel"]]

    for _ in range(max_pasos):
        if q_table is None:
            action = int(env.action_space.sample())
        else:
            action = int(np.argmax(q_table[obs]))

        obs, reward, terminated, truncated, info = env.step(action)
        recompensa_acum += reward
        historial_recompensa.append(recompensa_acum)
        historial_nivel.append(info["nivel"])

        if terminated or truncated:
            break

    return historial_recompensa, historial_nivel


try:
    modelos = cargar_modelos()
except Exception as exc:
    st.error(f"No fue posible cargar los archivos en {MODELS_DIR}: {exc}")
    st.stop()

# ---------------------------------------------------------------------
# ENCABEZADO
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="masthead">
        <div>
            <h1 class="masthead-title">EduAdapt</h1>
            <div class="masthead-sub">
                Sistema de detección temprana de riesgo académico y tutoría adaptativa
            </div>
        </div>
        <div class="masthead-meta">
            Prototipo integrado<br>
            Supervisado / K-Means / Q-Learning / CNN
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# BARRA LATERAL (100 % EN ESPAÑOL)
# ---------------------------------------------------------------------
OPCIONES_SI_NO = {"Sí": "yes", "No": "no"}
OPCIONES_SEXO = {"Femenino": "F", "Masculino": "M"}

with st.sidebar:
    st.markdown("### Expediente del estudiante")

    usar_parciales = st.toggle(
        "Incluir calificaciones parciales (G1 y G2)",
        value=True,
        help="Desactívalo para evaluar riesgo en etapa temprana sin evaluaciones previas.",
    )

    st.markdown('<div class="sidebar-section">Hábitos y asistencia</div>', unsafe_allow_html=True)
    studytime = st.slider("Tiempo de estudio semanal (1: <2h, 4: >10h)", 1, 4, 2)
    freetime = st.slider("Tiempo libre (1: muy bajo, 5: muy alto)", 1, 5, 3)
    goout = st.slider("Frecuencia de salidas (1: baja, 5: alta)", 1, 5, 3)
    absences = st.number_input("Faltas acumuladas", min_value=0, max_value=93, value=4, step=1)

    st.markdown('<div class="sidebar-section">Antecedentes y apoyo</div>', unsafe_allow_html=True)
    failures = st.slider("Materias reprobadas previamente", 0, 3, 0)
    famsup_lbl = st.selectbox("Apoyo educativo familiar", ["Sí", "No"], index=0)
    schoolsup_lbl = st.selectbox("Apoyo extraescolar", ["No", "Sí"], index=0)
    higher_lbl = st.selectbox("Interés en educación superior", ["Sí", "No"], index=0)
    internet_lbl = st.selectbox("Acceso a internet en el hogar", ["Sí", "No"], index=0)

    if usar_parciales:
        st.markdown('<div class="sidebar-section">Evaluaciones parciales (0 a 20)</div>', unsafe_allow_html=True)
        g1 = st.slider("Primer parcial (G1)", 0, 20, 11)
        g2 = st.slider("Segundo parcial (G2)", 0, 20, 11)
    else:
        g1, g2 = 11, 11

    with st.expander("Variables demográficas adicionales"):
        age = st.slider("Edad", 15, 22, 17)
        sex_lbl = st.selectbox("Sexo", ["Femenino", "Masculino"], index=0)
        medu = st.slider("Escolaridad materna (0 a 4)", 0, 4, 2)
        fedu = st.slider("Escolaridad paterna (0 a 4)", 0, 4, 2)
        dalc = st.slider("Consumo de alcohol entre semana (1 a 5)", 1, 5, 1)
        walc = st.slider("Consumo de alcohol fin de semana (1 a 5)", 1, 5, 2)
        health = st.slider("Estado de salud reportado (1 a 5)", 1, 5, 3)

datos_estudiante = VALORES_BASE_ESTUDIANTE.copy()
datos_estudiante.update({
    "sex": OPCIONES_SEXO[sex_lbl],
    "age": int(age),
    "Medu": int(medu),
    "Fedu": int(fedu),
    "studytime": int(studytime),
    "failures": int(failures),
    "schoolsup": OPCIONES_SI_NO[schoolsup_lbl],
    "famsup": OPCIONES_SI_NO[famsup_lbl],
    "higher": OPCIONES_SI_NO[higher_lbl],
    "internet": OPCIONES_SI_NO[internet_lbl],
    "freetime": int(freetime),
    "goout": int(goout),
    "Dalc": int(dalc),
    "Walc": int(walc),
    "health": int(health),
    "absences": int(absences),
    "G1": int(g1),
    "G2": int(g2),
})

df_estudiante = pd.DataFrame([datos_estudiante])

if usar_parciales:
    modelo_sup = modelos["sup_con_g"]
    X_sup = df_estudiante
    etiqueta_modelo_sup = "Modelo con evaluaciones parciales (G1 y G2)"
else:
    modelo_sup = modelos["sup_sin_g"]
    X_sup = df_estudiante.drop(columns=["G1", "G2"])
    etiqueta_modelo_sup = "Modelo de detección temprana (sin G1 ni G2)"

prob_reprobar = float(modelo_sup.predict_proba(X_sup)[0, 1])
pred_riesgo = int(modelo_sup.predict(X_sup)[0])

X_unsup = pd.DataFrame(
    [[studytime, freetime, absences, goout]],
    columns=["studytime", "freetime", "absences", "goout"],
)
X_unsup_scaled = modelos["scaler_unsup"].transform(X_unsup)
cluster_id = int(modelos["kmeans"].predict(X_unsup_scaled)[0])
perfil_info = PERFILES_CLUSTER[cluster_id]

if prob_reprobar >= 0.60:
    nivel_sugerido = 0
elif prob_reprobar >= 0.30:
    nivel_sugerido = 1
else:
    nivel_sugerido = 2

# ---------------------------------------------------------------------
# NAVEGACIÓN PRINCIPAL
# ---------------------------------------------------------------------
tab_diag, tab_rl, tab_cnn = st.tabs([
    "01 · Diagnóstico académico",
    "02 · Tutor adaptativo",
    "03 · Evaluación manuscrita",
])

# ---------------------------------------------------------------------
# 01 · SUPERVISADO + NO SUPERVISADO
# ---------------------------------------------------------------------
with tab_diag:
    col1, col2 = st.columns(2, gap="large")

    with col1:
        color_barra = COLOR_ALERT if pred_riesgo == 1 else COLOR_OK
        clase_tag = "status-risk" if pred_riesgo == 1 else "status-ok"
        texto_tag = "RIESGO DE REPROBACIÓN" if pred_riesgo == 1 else "PRONÓSTICO FAVORABLE"

        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-label">Aprendizaje supervisado · {etiqueta_modelo_sup}</div>
                <div class="panel-value">{prob_reprobar * 100:.1f}%</div>
                <div class="panel-note">Probabilidad estimada de calificación final inferior a 10 (G3 &lt; 10)</div>
                <div class="prob-track">
                    <div class="prob-fill" style="width: {min(max(prob_reprobar * 100, 1.5), 100.0):.1f}%; background-color: {color_barra};"></div>
                </div>
                <span class="status-tag {clase_tag}">{texto_tag}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if pred_riesgo == 1:
            st.markdown(
                """
                <div class="callout-box callout-risk">
                    <strong>Dictamen:</strong> El estudiante presenta indicadores compatibles con riesgo
                    académico. Se recomienda iniciar una secuencia de refuerzo en el módulo de tutoría adaptativa.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="callout-box callout-ok">
                    <strong>Dictamen:</strong> Los indicadores actuales son consistentes con aprobación del curso.
                    Puede asignarse práctica regular o de profundización según el perfil de estudio.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col2:
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-label">Aprendizaje no supervisado · Agrupamiento K-Means (k = 4)</div>
                <div class="panel-value">Clúster {cluster_id}</div>
                <div class="panel-note"><strong>{perfil_info['nombre']}</strong></div>
                <div class="panel-note" style="margin-top: 0.45rem;">{perfil_info['descripcion']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="callout-box">
                <strong>Estrategia sugerida:</strong> {perfil_info['estrategia']}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Indicadores de hábito utilizados en el perfilado")
    resumen_habitos = pd.DataFrame({
        "Variable": [
            "Tiempo de estudio semanal",
            "Tiempo libre disponible",
            "Faltas acumuladas",
            "Frecuencia de salidas",
        ],
        "Valor ingresado": [studytime, freetime, absences, goout],
        "Escala de referencia": ["1 a 4", "1 a 5", "0 a 93", "1 a 5"],
    })
    st.table(resumen_habitos)

# ---------------------------------------------------------------------
# 02 · APRENDIZAJE POR REFUERZO (Q-LEARNING)
# ---------------------------------------------------------------------
with tab_rl:
    st.markdown(
        f"""
        <div class="callout-box">
            A partir de la probabilidad de reprobación estimada (<strong>{prob_reprobar * 100:.1f}%</strong>),
            el nivel inicial sugerido para el estudiante es <strong>{NIVELES_TEXTO[nivel_sugerido]}</strong>.
            Ajuste el estado actual para consultar la política almacenada en <code>q_table_tutor.npy</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_sel1, c_sel2 = st.columns(2, gap="large")
    with c_sel1:
        nivel_rl = st.selectbox(
            "Nivel estimado del estudiante",
            options=[0, 1, 2],
            index=nivel_sugerido,
            format_func=lambda x: f"{x} — {NIVELES_TEXTO[x]}",
        )
    with c_sel2:
        ultima_dif = st.selectbox(
            "Dificultad del ejercicio previo",
            options=[None, 0, 1, 2],
            index=0,
            format_func=lambda x: "Sin ejercicio previo (estado inicial)"
            if x is None
            else f"{x} — {DIFICULTADES_TEXTO[x]}",
        )

    estado_idx = codificar_estado_rl(nivel_rl, ultima_dif)
    q_vals = modelos["q_table"][estado_idx]
    accion_rec = int(np.argmax(q_vals))
    dif_recomendada = DIFICULTADES_TEXTO[accion_rec]
    st.session_state["accion_rec"] = accion_rec

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-label">Estado codificado</div>
                <div class="panel-value">{estado_idx}</div>
                <div class="panel-note">Espacio discreto (0 a 9)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-label">Acción recomendada</div>
                <div class="panel-value">{dif_recomendada}</div>
                <div class="panel-note">Índice de acción: {accion_rec}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="panel-card">
                <div class="panel-label">Valor Q óptimo</div>
                <div class="panel-value">{q_vals[accion_rec]:.2f}</div>
                <div class="panel-note">Retorno esperado para el estado {estado_idx}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    fig_q, ax_q = plt.subplots(figsize=(7.5, 3.0))
    fig_q.patch.set_facecolor(COLOR_CARD)
    etiquetas_acc = ["0 — Fácil", "1 — Medio", "2 — Difícil"]
    colores_barras = [
        COLOR_NAVY if i == accion_rec else "#C5CBD4" for i in range(3)
    ]
    barras = ax_q.bar(etiquetas_acc, q_vals, color=colores_barras, width=0.45)
    estilizar_eje(ax_q)
    ax_q.set_title(f"Valores Q por acción disponible (estado {estado_idx})", fontsize=10.5, pad=10)
    ax_q.set_ylabel("Valor Q", fontsize=9.5)
    for b, val in zip(barras, q_vals):
        ax_q.text(
            b.get_x() + b.get_width() / 2,
            val + (0.03 * max(abs(q_vals).max(), 1.0)),
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=COLOR_INK,
        )
    plt.tight_layout()
    st.pyplot(fig_q)
    plt.close(fig_q)

    st.divider()
    st.markdown("#### Simulación comparativa de episodio (30 ejercicios)")
    col_seed, col_btn = st.columns([1, 2])
    with col_seed:
        seed_sim = st.number_input("Semilla aleatoria", min_value=0, max_value=9999, value=42)
    with col_btn:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        ejecutar_sim = st.button("Ejecutar simulación Q-Learning vs. aleatoria")

    if ejecutar_sim:
        rec_rl, niv_rl = simular_episodio_rl(modelos["q_table"], max_pasos=30, seed=int(seed_sim))
        rec_rand, niv_rand = simular_episodio_rl(None, max_pasos=30, seed=int(seed_sim))

        fig_sim, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        fig_sim.patch.set_facecolor(COLOR_CARD)
        pasos = range(1, len(rec_rl) + 1)

        axes[0].plot(pasos, rec_rl, label="Política Q-Learning", color=COLOR_NAVY, linewidth=2)
        axes[0].plot(pasos, rec_rand, label="Política aleatoria", color=COLOR_SLATE, linestyle="--", linewidth=1.6)
        estilizar_eje(axes[0])
        axes[0].set_title("Recompensa acumulada", fontsize=10.5)
        axes[0].set_xlabel("Paso", fontsize=9)
        axes[0].set_ylabel("Recompensa", fontsize=9)
        axes[0].legend(frameon=False, fontsize=8.5)

        axes[1].plot(range(len(niv_rl)), niv_rl, label="Política Q-Learning", color=COLOR_NAVY, linewidth=2)
        axes[1].plot(range(len(niv_rand)), niv_rand, label="Política aleatoria", color=COLOR_SLATE, linestyle="--", linewidth=1.6)
        estilizar_eje(axes[1])
        axes[1].set_title("Evolución del nivel del estudiante", fontsize=10.5)
        axes[1].set_xlabel("Paso", fontsize=9)
        axes[1].set_ylabel("Nivel (0: Bajo, 2: Alto)", fontsize=9)
        axes[1].set_yticks([0, 1, 2])
        axes[1].legend(frameon=False, fontsize=8.5)

        plt.tight_layout()
        st.pyplot(fig_sim)
        plt.close(fig_sim)

        st.markdown(
            f"""
            <div class="callout-box">
                <strong>Resultado del episodio:</strong>
                Política Q-Learning alcanzó recompensa final <strong>{rec_rl[-1]:.1f}</strong>
                (nivel <strong>{NIVELES_TEXTO[niv_rl[-1]]}</strong>), frente a
                <strong>{rec_rand[-1]:.1f}</strong> (nivel <strong>{NIVELES_TEXTO[niv_rand[-1]]}</strong>)
                de la política aleatoria.
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------
# 03 · RED NEURONAL CONVOLUCIONAL (MNIST)
# ---------------------------------------------------------------------
with tab_cnn:
    accion_actual = st.session_state.get("accion_rec", 0)
    ejercicios_disp = BANCO_EJERCICIOS[accion_actual]

    st.markdown(
        f"""
        <div class="callout-box">
            Dificultad asignada por el tutor adaptativo:
            <strong>{DIFICULTADES_TEXTO[accion_actual]}</strong>.
            Seleccione un ejercicio, escriba el dígito de respuesta (0 a 9) y cargue la imagen para su verificación con la CNN.
        </div>
        """,
        unsafe_allow_html=True,
    )

    idx_ej = st.selectbox(
        "Ejercicio asignado",
        options=range(len(ejercicios_disp)),
        format_func=lambda i: ejercicios_disp[i]["enunciado"],
    )
    ejercicio_activo = ejercicios_disp[idx_ej]

    st.markdown(
        f'<div class="exercise-prompt">{ejercicio_activo["enunciado"]}</div>',
        unsafe_allow_html=True,
    )

    col_up, col_opt = st.columns([2, 1])
    with col_up:
        archivo = st.file_uploader(
            "Cargar imagen del dígito manuscrito (PNG, JPG, JPEG)",
            type=["png", "jpg", "jpeg"],
        )
    with col_opt:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        usar_centrado = st.checkbox(
            "Recorte y centrado automático (20x20 en lienzo 28x28)",
            value=True,
        )
        usar_ejemplo = st.checkbox(
            "Probar con muestra generada de la respuesta esperada",
            value=False,
        )

    img_original = None
    if archivo is not None:
        img_original = Image.open(archivo)
    elif usar_ejemplo:
        img_original = generar_digito_sintetico(ejercicio_activo["respuesta"])

    if img_original is not None:
        digito_pred, probs, img_28 = predecir_digito(
            modelos["cnn"], img_original, usar_centrado=usar_centrado
        )
        confianza = float(probs[digito_pred]) * 100
        esperado = ejercicio_activo["respuesta"]
        es_correcto = digito_pred == esperado

        c1, c2, c3 = st.columns([1, 1, 2], gap="medium")
        with c1:
            st.image(img_original, caption="Imagen ingresada", width=175)
        with c2:
            st.image(img_28, caption="Tensor de entrada (28x28)", width=175)
        with c3:
            clase_res = "status-ok" if es_correcto else "status-risk"
            texto_res = "RESPUESTA CORRECTA" if es_correcto else "RESPUESTA INCORRECTA"
            detalle = (
                f"Coincide con la solución esperada ({esperado}). Recompensa asignada: +1."
                if es_correcto
                else f"La red clasificó el trazo como {digito_pred}; la solución esperada es {esperado}."
            )
            st.markdown(
                f"""
                <div class="panel-card">
                    <div class="panel-label">Clasificación CNN (EduAdaptCNN)</div>
                    <div class="panel-value">Dígito {digito_pred}</div>
                    <div class="panel-note">Confianza del modelo: {confianza:.1f}%</div>
                    <span class="status-tag {clase_res}">{texto_res}</span>
                    <div class="panel-note" style="margin-top: 0.65rem;">{detalle}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        fig_p, ax_p = plt.subplots(figsize=(8.0, 2.8))
        fig_p.patch.set_facecolor(COLOR_CARD)
        digitos = [str(i) for i in range(10)]
        colores_p = [
            COLOR_NAVY if i == digito_pred else "#C5CBD4" for i in range(10)
        ]
        ax_p.bar(digitos, probs, color=colores_p, width=0.55)
        estilizar_eje(ax_p)
        ax_p.set_title("Distribución de probabilidad por clase (0 a 9)", fontsize=10.5, pad=8)
        ax_p.set_xlabel("Dígito", fontsize=9)
        ax_p.set_ylabel("Probabilidad", fontsize=9)
        ax_p.set_ylim(0, 1.05)
        plt.tight_layout()
        st.pyplot(fig_p)
        plt.close(fig_p)
    else:
        st.caption(
            "Sin imagen cargada. Suba una fotografía de un dígito manuscrito o active la casilla de muestra de prueba."
        )