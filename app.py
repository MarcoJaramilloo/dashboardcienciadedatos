"""
Dashboard de Ciencia de Datos — Hiperstock Cía. Ltda.
Proyecto CAE#17 — Gestión de Calidad en TI — UTMACH 2026-E1
Fase 3 MIKE2.0: Solución de Ciencia de Datos
Aplicación de ISO/IEC 20000-1 y MIKE2.0
Autores: DualCore
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# ---------------------------------------------------------------------------
# CONSTANTES DE ESTILO (colores institucionales del documento del proyecto)
# ---------------------------------------------------------------------------
COLOR_NARANJA = "#E8561E"
COLOR_AZUL = "#1F3862"
COLOR_VERDE = "#2E7D32"
COLOR_ROJO = "#C0392B"
COLOR_AMARILLO = "#B7950B"
COLOR_GRIS = "#6B7280"

ZONAS = ["Norte", "Sur", "Centro", "Periférica"]
ZONAS_PELIGROSAS = ["Norte", "Periférica"]
CONDUCTORES = [f"C{str(i).zfill(3)}" for i in range(1, 7)]
HORARIOS = ["Mañana", "Tarde", "Tarde-Noche"]
MOTIVOS = ["zona_peligrosa", "tienda_cerrada", "cliente_inactivo", "otros"]
MOTIVO_COLORS = {
    "zona_peligrosa": COLOR_ROJO,
    "tienda_cerrada": COLOR_NARANJA,
    "cliente_inactivo": "#F1C40F",
    "otros": COLOR_GRIS,
}
ZONA_COLORS = {"Norte": COLOR_NARANJA, "Sur": COLOR_AZUL, "Centro": COLOR_VERDE, "Periférica": "#8E44AD"}

# Tintes muy claros de cada color de marca, usados como fondo de las tarjetas KPI
TINTE_AZUL = "#EAF0F7"
TINTE_NARANJA = "#FDF0EA"
TINTE_AMARILLO = "#FBF3DD"
TINTE_ROJO = "#FBEAE8"
TINTE_VERDE = "#E9F7EE"
TINTE_GRIS = "#F3F4F6"

DIAS_SEMANA_ES = {0: "Lunes", 1: "Martes", 2: "Miércoles", 3: "Jueves", 4: "Viernes", 5: "Sábado", 6: "Domingo"}
ORDEN_DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]

N_CLIENTES_RECURRENTES = 90

# Preguntas analíticas que responde el dashboard y en qué pestaña se abordan
PREGUNTAS_ANALITICAS = [
    ("¿Qué zonas de reparto concentran la mayor tasa de entregas fallidas y cuáles se deben a peligrosidad del sector?",
     "📊 Análisis por Zona y Conductor"),
    ("¿Qué conductores evitan con mayor frecuencia ciertas zonas y en qué horarios ocurre esto?",
     "📊 Análisis por Zona y Conductor · 📈 Evolución Temporal"),
    ("¿Qué clientes presentan historial repetido de \"tienda cerrada\" o \"dueño ausente\" y deberían marcarse como inactivos en la base de datos?",
     "👥 Clientes Inactivos"),
    ("¿Cuántos pedidos se despachan mensualmente hacia clientes que llevan más de 60 días sin recibir una entrega exitosa?",
     "👥 Clientes Inactivos (KPI superior)"),
    ("¿Cuánto tiempo y combustible se pierde en rutas con clientes inactivos o de difícil acceso?",
     "KPI \"Pedidos Despachados en Vano\" · 👥 Clientes Inactivos"),
    ("¿En qué días de la semana y franjas horarias hay mayor tasa de \"tienda cerrada\"? (para optimizar el horario de visita)",
     "📈 Evolución Temporal"),
    ("¿Los clientes nuevos presentan mayor tasa de entrega fallida que los clientes recurrentes?",
     "📊 Análisis por Zona y Conductor (gráfico inferior)"),
    ("¿Existe relación entre la zona de peligrosidad y el conductor asignado a esa ruta?",
     "📊 Análisis por Zona y Conductor (mapa de calor)"),
    ("¿Es posible anticipar, antes del despacho, qué pedidos tienen mayor riesgo de entrega fallida según la zona, el historial del cliente y el horario?",
     "🤖 Modelo Predictivo"),
    ("¿Ha disminuido la tasa de entregas fallidas en zonas donde se cambiaron los horarios de visita o se asignaron conductores distintos?",
     "📈 Evolución Temporal (filtrando por conductor/horario en la barra lateral)"),
]


# ---------------------------------------------------------------------------
# GENERACIÓN DE DATOS SINTÉTICOS (Fase 2 - Recopilación, simulada)
# ---------------------------------------------------------------------------
def _dias_sin_entrega(rng, size):
    """Mezcla 75% clientes 'normales' (0-45 días) y 25% en riesgo (46-90 días)."""
    en_riesgo = rng.random(size) < 0.25
    dias_bajo = rng.integers(0, 46, size)
    dias_alto = rng.integers(46, 91, size)
    return np.where(en_riesgo, dias_alto, dias_bajo)


@st.cache_data
def generar_datos(n_pedidos: int = 800, semilla: int = 42) -> pd.DataFrame:
    """Genera un dataset sintético de pedidos de Hiperstock Cía. Ltda.

    Refleja los 3 problemas reales de la empresa: (1) zonas con restricción
    de acceso por seguridad, (2) tiendas cerradas / cliente ausente, y
    (3) clientes inactivos que siguen despachándose en la ruta.
    """
    rng = np.random.default_rng(semilla)

    fecha_fin = pd.Timestamp.today().normalize()
    fecha_inicio = fecha_fin - pd.DateOffset(months=12)
    dias_totales = (fecha_fin - fecha_inicio).days
    offsets = rng.integers(0, dias_totales, n_pedidos)
    fechas = fecha_inicio + pd.to_timedelta(offsets, unit="D")

    conductor = rng.choice(CONDUCTORES, size=n_pedidos)
    tipo_cliente = rng.choice(["Nuevo", "Recurrente"], size=n_pedidos, p=[0.40, 0.60])
    es_nuevo = tipo_cliente == "Nuevo"

    # --- Dimensión cliente: los clientes recurrentes repiten cliente_id (y
    # por tanto zona, historial e inactividad) a lo largo de sus pedidos;
    # los nuevos generan un cliente_id propio de un solo pedido. ---
    pool_recurrentes = [f"CLI-R{str(i).zfill(3)}" for i in range(1, N_CLIENTES_RECURRENTES + 1)]
    p_historial = [0.45, 0.25, 0.15, 0.08, 0.04, 0.03]  # P(historial>=3) = 15%

    zona_recurrente = dict(zip(pool_recurrentes, rng.choice(ZONAS, size=len(pool_recurrentes), p=[0.25] * 4)))
    hist_recurrente = dict(zip(pool_recurrentes, rng.choice([0, 1, 2, 3, 4, 5], size=len(pool_recurrentes), p=p_historial)))
    dias_recurrente = dict(zip(pool_recurrentes, _dias_sin_entrega(rng, len(pool_recurrentes))))

    n_nuevo = int(es_nuevo.sum())
    clientes_nuevos = [f"CLI-N{str(i).zfill(4)}" for i in range(1, n_nuevo + 1)]
    zona_nueva = dict(zip(clientes_nuevos, rng.choice(ZONAS, size=n_nuevo, p=[0.25] * 4)))
    hist_nuevo = dict(zip(clientes_nuevos, rng.choice([0, 1, 2, 3, 4, 5], size=n_nuevo, p=p_historial)))
    dias_nuevo = dict(zip(clientes_nuevos, _dias_sin_entrega(rng, n_nuevo)))

    cliente_id = np.empty(n_pedidos, dtype=object)
    idx_recurrente = np.where(~es_nuevo)[0]
    idx_nuevo = np.where(es_nuevo)[0]
    cliente_id[idx_recurrente] = rng.choice(pool_recurrentes, size=len(idx_recurrente))
    cliente_id[idx_nuevo] = clientes_nuevos

    mapa_zona = {**zona_recurrente, **zona_nueva}
    mapa_hist = {**hist_recurrente, **hist_nuevo}
    mapa_dias = {**dias_recurrente, **dias_nuevo}

    zona = np.array([mapa_zona[c] for c in cliente_id])
    historial_cierres = np.array([mapa_hist[c] for c in cliente_id])
    dias_sin_entrega_exitosa = np.array([mapa_dias[c] for c in cliente_id])
    cliente_activo = historial_cierres < 3

    # --- Atributos propios de cada intento de entrega (varían pedido a pedido) ---
    zona_peligrosa = np.isin(zona, ZONAS_PELIGROSAS) & (rng.random(n_pedidos) < 0.20)
    horario_visita = rng.choice(HORARIOS, size=n_pedidos, p=[0.35, 0.35, 0.30])
    intento_numero = rng.choice([1, 2], size=n_pedidos, p=[0.85, 0.15])

    # --- Probabilidad de fallo (prioridad: zona peligrosa > cliente inactivo
    # > tienda con cierres ocasionales > riesgo base), con ajustes por
    # horario y por ser un segundo intento.
    #
    # Nota de calibración: la población base ("otros"/sin causa especial)
    # cubre ~60% de los pedidos, por lo que probabilidades altas en las
    # demás categorías (p. ej. 80%/70% para cliente inactivo) terminan
    # dominando el Pareto pese a tener menor prevalencia que zona_peligrosa.
    # Para que el diagrama de Pareto refleje la narrativa real del negocio
    # (zona_peligrosa como causa #1, según el Problema 1 descrito), se
    # calibraron estas probabilidades hacia abajo en vez de usar 80%/70%/10%
    # literales. ---
    prob_base = np.select(
        [zona_peligrosa, historial_cierres >= 3, historial_cierres == 2],
        [0.65, 0.27, 0.20],
        default=0.04,
    )
    prob_fallo = prob_base.copy()
    prob_fallo = np.where(horario_visita == "Tarde-Noche", prob_fallo + 0.15, prob_fallo)
    prob_fallo = np.where(intento_numero == 2, prob_fallo - 0.20, prob_fallo)
    prob_fallo = np.clip(prob_fallo, 0.02, 0.97)

    entrega_fallida = (rng.random(n_pedidos) < prob_fallo).astype(int)

    motivo_fallo_base = np.select(
        [zona_peligrosa, historial_cierres >= 3, historial_cierres == 2],
        ["zona_peligrosa", "cliente_inactivo", "tienda_cerrada"],
        default="otros",
    )
    motivo_fallo = np.where(entrega_fallida == 1, motivo_fallo_base, None)

    df = pd.DataFrame(
        {
            "numero_pedido": [f"PED-{100000 + i}" for i in range(n_pedidos)],
            "fecha_pedido": fechas,
            "cliente_id": cliente_id,
            "zona": zona,
            "conductor": conductor,
            "tipo_cliente": tipo_cliente,
            "cliente_nuevo": es_nuevo,
            "zona_peligrosa": zona_peligrosa,
            "historial_cierres": historial_cierres,
            "cliente_activo": cliente_activo,
            "dias_sin_entrega_exitosa": dias_sin_entrega_exitosa,
            "horario_visita": horario_visita,
            "intento_numero": intento_numero,
            "entrega_fallida": entrega_fallida,
            "resultado_entrega": np.where(entrega_fallida == 1, "Fallido", "Entregado"),
            "motivo_fallo": motivo_fallo,
        }
    ).sort_values("fecha_pedido").reset_index(drop=True)

    df["mes"] = df["fecha_pedido"].dt.to_period("M").astype(str)
    df["dia_semana"] = df["fecha_pedido"].dt.dayofweek.map(DIAS_SEMANA_ES)
    return df


# ---------------------------------------------------------------------------
# FILTROS (SIDEBAR)
# ---------------------------------------------------------------------------
def render_sidebar(df: pd.DataFrame):
    """Renderiza la barra lateral con los filtros interactivos y devuelve
    el DataFrame filtrado junto con la ventana de fechas seleccionada."""
    st.sidebar.markdown(
        f"""
        <div style="background-color:{TINTE_NARANJA}; border:1px solid #EAD9CE; border-left:5px solid {COLOR_NARANJA};
                    padding:14px; border-radius:8px; margin-bottom:14px;">
            <h3 style="color:{COLOR_AZUL}; margin:0; font-size:1.05rem;">📦 Dashboard de Calidad de Datos</h3>
            <p style="color:#6B7280; margin:0; font-size:0.85rem;">Hiperstock Cía. Ltda.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fecha_min = df["fecha_pedido"].min().date()
    fecha_max = df["fecha_pedido"].max().date()

    st.sidebar.subheader("Filtros")

    rango_fechas = st.sidebar.date_input(
        "Rango de fechas",
        value=(fecha_min, fecha_max),
        min_value=fecha_min,
        max_value=fecha_max,
        key="flt_fecha",
    )
    zona_sel = st.sidebar.multiselect("Zona", options=ZONAS, default=ZONAS, key="flt_zona")
    cliente_sel = st.sidebar.multiselect(
        "Tipo de cliente", options=["Nuevo", "Recurrente"], default=["Nuevo", "Recurrente"], key="flt_cliente"
    )
    conductor_sel = st.sidebar.multiselect(
        "Conductor", options=CONDUCTORES, default=CONDUCTORES, key="flt_conductor"
    )
    motivo_sel = st.sidebar.multiselect(
        "Motivo de fallo", options=MOTIVOS, default=MOTIVOS, key="flt_motivo"
    )
    horario_sel = st.sidebar.multiselect(
        "Horario de visita", options=HORARIOS, default=HORARIOS, key="flt_horario"
    )

    if st.sidebar.button("🔄 Restablecer filtros", use_container_width=True):
        for k in ["flt_fecha", "flt_zona", "flt_cliente", "flt_conductor", "flt_motivo", "flt_horario"]:
            st.session_state.pop(k, None)
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.caption("Proyecto CAE#17 — Gestión de Calidad de TI — UTMACH 2026")

    # Normalizar rango de fechas (el widget puede devolver una sola fecha mientras el usuario elige)
    if isinstance(rango_fechas, tuple) and len(rango_fechas) == 2:
        f_inicio, f_fin = rango_fechas
    else:
        f_inicio, f_fin = fecha_min, fecha_max

    if not zona_sel:
        zona_sel = ZONAS
    if not cliente_sel:
        cliente_sel = ["Nuevo", "Recurrente"]
    if not conductor_sel:
        conductor_sel = CONDUCTORES
    if not motivo_sel:
        motivo_sel = MOTIVOS
    if not horario_sel:
        horario_sel = HORARIOS

    # Las entregas exitosas no tienen motivo_fallo (NaN): el filtro de motivo
    # solo debe restringir los pedidos FALLIDOS, para no vaciar el resto del
    # dashboard cuando el usuario deja la selección por defecto (todos).
    mask_motivo = (df["entrega_fallida"] == 0) | (df["motivo_fallo"].isin(motivo_sel))

    mask = (
        (df["fecha_pedido"].dt.date >= f_inicio)
        & (df["fecha_pedido"].dt.date <= f_fin)
        & (df["zona"].isin(zona_sel))
        & (df["tipo_cliente"].isin(cliente_sel))
        & (df["conductor"].isin(conductor_sel))
        & mask_motivo
        & (df["horario_visita"].isin(horario_sel))
    )
    df_filtrado = df.loc[mask].copy()

    filtros = {
        "f_inicio": f_inicio,
        "f_fin": f_fin,
        "zona_sel": zona_sel,
        "cliente_sel": cliente_sel,
        "conductor_sel": conductor_sel,
        "motivo_sel": motivo_sel,
        "horario_sel": horario_sel,
    }
    return df_filtrado, filtros


def obtener_periodo_anterior(df: pd.DataFrame, filtros: dict) -> pd.DataFrame:
    """Construye el subconjunto del período inmediatamente anterior (misma
    duración y mismos filtros categóricos) para calcular deltas de KPI."""
    duracion = (filtros["f_fin"] - filtros["f_inicio"]).days + 1
    f_fin_prev = filtros["f_inicio"] - pd.Timedelta(days=1)
    f_inicio_prev = f_fin_prev - pd.Timedelta(days=duracion - 1)

    mask_motivo = (df["entrega_fallida"] == 0) | (df["motivo_fallo"].isin(filtros["motivo_sel"]))

    mask = (
        (df["fecha_pedido"].dt.date >= f_inicio_prev)
        & (df["fecha_pedido"].dt.date <= f_fin_prev)
        & (df["zona"].isin(filtros["zona_sel"]))
        & (df["tipo_cliente"].isin(filtros["cliente_sel"]))
        & (df["conductor"].isin(filtros["conductor_sel"]))
        & mask_motivo
        & (df["horario_visita"].isin(filtros["horario_sel"]))
    )
    return df.loc[mask].copy()


# ---------------------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------------------
def calcular_kpis(df: pd.DataFrame) -> dict:
    """Calcula las métricas clave (KPIs) del nuevo escenario operativo."""
    total = len(df)
    if total == 0:
        return {"total_pedidos": 0, "tasa_fallo": 0.0, "n_zona_peligrosa": 0,
                "pct_zona_peligrosa": 0.0, "clientes_inactivos": 0, "pedidos_en_vano": 0}
    n_zona_peligrosa = int(df["zona_peligrosa"].sum())
    return {
        "total_pedidos": total,
        "tasa_fallo": df["entrega_fallida"].mean() * 100,
        "n_zona_peligrosa": n_zona_peligrosa,
        "pct_zona_peligrosa": n_zona_peligrosa / total * 100,
        "clientes_inactivos": df.loc[df["dias_sin_entrega_exitosa"] > 60, "cliente_id"].nunique(),
        "pedidos_en_vano": int(df["motivo_fallo"].isin(["tienda_cerrada", "cliente_inactivo"]).sum()),
    }


def _tarjeta_kpi(col, titulo, valor_str, delta, invertir_bueno, color_acento, color_fondo="#FFFFFF"):
    """Renderiza una tarjeta KPI clara: fondo blanco/tinte suave, borde de
    acento coloreado y texto oscuro (diseño profesional, alto contraste)."""
    if delta is None:
        delta_html = '<span style="color:#9CA3AF; font-size:0.8rem;">sin período previo</span>'
    else:
        sube = delta > 0
        # Si "invertir_bueno" es True, subir es malo (rojo) y bajar es bueno (verde)
        if invertir_bueno:
            color_delta = "#C0392B" if sube else "#1E8449"
        else:
            color_delta = "#1E8449" if sube else "#C0392B"
        flecha = "▲" if sube else ("▼" if delta < 0 else "►")
        delta_html = f'<span style="color:{color_delta}; font-size:0.85rem; font-weight:600;">{flecha} {abs(delta):.1f}</span>'

    with col:
        st.markdown(
            f"""
            <div style="background-color:{color_fondo}; border:1px solid #E5E7EB; border-left:5px solid {color_acento};
                        padding:16px 14px; border-radius:8px; min-height:118px; box-shadow:0 1px 2px rgba(0,0,0,0.05);">
                <p style="color:#6B7280; margin:0; font-size:0.78rem; font-weight:600; text-transform:uppercase; letter-spacing:0.02em;">{titulo}</p>
                <p style="color:{COLOR_AZUL}; margin:6px 0 4px 0; font-size:1.75rem; font-weight:700;">{valor_str}</p>
                {delta_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_kpis(kpis: dict, kpis_prev: dict | None = None):
    """Renderiza las 5 tarjetas de KPI en columnas."""
    cols = st.columns(5)
    prev = kpis_prev or {}

    fallo_alto = kpis["tasa_fallo"] > 25
    color_fallo_acento = COLOR_ROJO if fallo_alto else COLOR_VERDE
    color_fallo_fondo = TINTE_ROJO if fallo_alto else TINTE_VERDE

    _tarjeta_kpi(
        cols[0], "Total Pedidos", f"{kpis['total_pedidos']:,}",
        (kpis["total_pedidos"] - prev.get("total_pedidos")) if kpis_prev else None,
        invertir_bueno=False, color_acento=COLOR_AZUL, color_fondo=TINTE_AZUL,
    )
    _tarjeta_kpi(
        cols[1], "Tasa de Entregas Fallidas", f"{kpis['tasa_fallo']:.1f}%",
        (kpis["tasa_fallo"] - prev.get("tasa_fallo")) if kpis_prev else None,
        invertir_bueno=True, color_acento=color_fallo_acento, color_fondo=color_fallo_fondo,
    )
    _tarjeta_kpi(
        cols[2], "Pedidos en Zonas Peligrosas",
        f"{kpis['n_zona_peligrosa']:,} ({kpis['pct_zona_peligrosa']:.1f}%)",
        (kpis["n_zona_peligrosa"] - prev.get("n_zona_peligrosa")) if kpis_prev else None,
        invertir_bueno=True, color_acento=COLOR_NARANJA, color_fondo=TINTE_NARANJA,
    )
    _tarjeta_kpi(
        cols[3], "Clientes Inactivos Detectados", f"{kpis['clientes_inactivos']:,}",
        (kpis["clientes_inactivos"] - prev.get("clientes_inactivos")) if kpis_prev else None,
        invertir_bueno=True, color_acento=COLOR_AMARILLO, color_fondo=TINTE_AMARILLO,
    )
    _tarjeta_kpi(
        cols[4], "Pedidos Despachados en Vano", f"{kpis['pedidos_en_vano']:,}",
        (kpis["pedidos_en_vano"] - prev.get("pedidos_en_vano")) if kpis_prev else None,
        invertir_bueno=True, color_acento=COLOR_GRIS, color_fondo=TINTE_GRIS,
    )


# ---------------------------------------------------------------------------
# SECCIÓN DE INFORMACIÓN — PREGUNTAS ANALÍTICAS
# ---------------------------------------------------------------------------
def render_preguntas():
    """Muestra, en un panel plegable, las preguntas analíticas que responde
    el dashboard y en qué pestaña se aborda cada una."""
    with st.expander("📋 Preguntas analíticas que responde este dashboard", expanded=False):
        for i, (pregunta, ubicacion) in enumerate(PREGUNTAS_ANALITICAS, start=1):
            st.markdown(
                f"""
                <div style="padding:10px 12px; border-radius:6px; background-color:#FAFAFA;
                            border:1px solid #EEEEEE; margin-bottom:8px;">
                    <p style="margin:0; color:{COLOR_AZUL}; font-weight:600; font-size:0.92rem;">{i}. {pregunta}</p>
                    <p style="margin:4px 0 0 0; color:#6B7280; font-size:0.82rem;">→ Se responde en: {ubicacion}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# PESTAÑA 1 — ANÁLISIS POR ZONA Y CONDUCTOR
# ---------------------------------------------------------------------------
def render_analisis_zona_conductor(df: pd.DataFrame):
    st.markdown("#### ¿Qué zonas y conductores concentran más entregas fallidas?")
    col_izq, col_der = st.columns(2)

    if df.empty:
        st.info("No hay datos para los filtros seleccionados.")
        return

    with col_izq:
        st.markdown("**Tasa de fallo por zona**")
        tasa_zona = df.groupby("zona")["entrega_fallida"].mean().reindex(ZONAS).fillna(0).sort_values() * 100

        pct_atribuible = {}
        for z in tasa_zona.index:
            fallidos_zona = df[(df["zona"] == z) & (df["entrega_fallida"] == 1)]
            pct_atribuible[z] = (
                (fallidos_zona["motivo_fallo"] == "zona_peligrosa").mean() * 100 if len(fallidos_zona) > 0 else 0
            )

        colores = [COLOR_ROJO if z in ZONAS_PELIGROSAS else COLOR_AZUL for z in tasa_zona.index]
        fig = go.Figure(
            go.Bar(
                x=tasa_zona.values, y=tasa_zona.index, orientation="h", marker_color=colores,
                text=[f"{v:.1f}% · {pct_atribuible[z]:.0f}% por zona peligrosa" for z, v in tasa_zona.items()],
                textposition="outside",
            )
        )
        fig.update_layout(xaxis_title="Tasa de fallo (%)", yaxis_title="Zona",
                           height=380, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("🔴 Las zonas marcadas en rojo (Norte y Periférica) tienen restricción de acceso por seguridad.")

    with col_der:
        st.markdown("**Tasa de fallo por conductor y zona**")
        pivot = (
            df.pivot_table(index="conductor", columns="zona", values="entrega_fallida", aggfunc="mean", fill_value=0)
            .reindex(columns=ZONAS) * 100
        )
        fig2, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(pivot, annot=True, fmt=".0f", cmap="Reds", ax=ax, cbar_kws={"label": "Tasa de fallo (%)"})
        ax.set_xlabel("Zona")
        ax.set_ylabel("Conductor")
        st.pyplot(fig2)
        plt.close(fig2)
        st.caption("Los conductores que más evitan zonas peligrosas aparecen con valores altos en Norte/Periférica.")

    st.markdown("---")
    st.markdown("**¿Los clientes nuevos fallan más que los recurrentes?**")
    tasa_tipo = (df.groupby("tipo_cliente")["entrega_fallida"].mean() * 100).reindex(["Nuevo", "Recurrente"])
    fig3 = go.Figure(
        go.Bar(
            x=tasa_tipo.index, y=tasa_tipo.values,
            marker_color=[COLOR_NARANJA, COLOR_AZUL],
            text=[f"{v:.1f}%" for v in tasa_tipo.values], textposition="outside",
        )
    )
    fig3.update_layout(yaxis_title="Tasa de fallo (%)", height=280, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig3, use_container_width=True)


# ---------------------------------------------------------------------------
# PESTAÑA 2 — PARETO DE CAUSAS
# ---------------------------------------------------------------------------
def render_pareto(df: pd.DataFrame):
    st.markdown("#### Diagrama de Pareto — Causas de entregas fallidas")
    fallidos = df[df["entrega_fallida"] == 1]

    if fallidos.empty:
        st.info("No hay entregas fallidas en el rango seleccionado.")
        return

    causas = fallidos["motivo_fallo"].value_counts()
    acumulado = causas.cumsum() / causas.sum() * 100
    colores_barras = [MOTIVO_COLORS.get(c, COLOR_GRIS) for c in causas.index]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=causas.index, y=causas.values, name="Frecuencia", marker_color=colores_barras),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=causas.index, y=acumulado.values, name="% Acumulado",
            mode="lines+markers", line=dict(color=COLOR_AZUL, width=3), marker=dict(size=8),
        ),
        secondary_y=True,
    )
    fig.add_hline(y=80, line_dash="dash", line_color="gray", secondary_y=True,
                  annotation_text="80%", annotation_position="right")
    fig.update_yaxes(title_text="Frecuencia (pedidos)", secondary_y=False)
    fig.update_yaxes(title_text="% acumulado", range=[0, 105], secondary_y=True)
    fig.update_layout(height=440, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("🔴 zona_peligrosa · 🟠 tienda_cerrada · 🟡 cliente_inactivo · ⚪ otros")

    st.markdown("**Detalle de causas**")
    tabla = pd.DataFrame({
        "Motivo de fallo": causas.index,
        "Frecuencia": causas.values,
        "% del total": (causas.values / causas.sum() * 100).round(1),
        "% Acumulado": acumulado.values.round(1),
    })
    st.dataframe(tabla, use_container_width=True, hide_index=True)

    n_causas_80 = int((acumulado <= 80).sum()) + 1
    st.caption(
        f"Las primeras **{min(n_causas_80, len(causas))}** causa(s) explican aproximadamente "
        f"el 80% de las entregas fallidas (regla 80/20)."
    )


# ---------------------------------------------------------------------------
# PESTAÑA 3 — EVOLUCIÓN TEMPORAL Y HORARIOS
# ---------------------------------------------------------------------------
def render_temporal(df: pd.DataFrame):
    st.markdown("#### Evolución temporal y horarios de mayor riesgo")
    if df.empty:
        st.info("No hay datos para los filtros seleccionados.")
        return

    col_izq, col_der = st.columns(2)

    with col_izq:
        st.markdown("**Tasa de fallo mensual desglosada por motivo principal**")
        total_mes = df.groupby("mes").size()
        fig = go.Figure()
        for motivo in MOTIVOS:
            conteo_mes = df[df["motivo_fallo"] == motivo].groupby("mes").size()
            tasa_mes = (conteo_mes / total_mes * 100).reindex(total_mes.index).fillna(0).sort_index()
            fig.add_trace(go.Scatter(
                x=tasa_mes.index, y=tasa_mes.values, mode="lines+markers",
                name=motivo, line=dict(color=MOTIVO_COLORS[motivo], width=2.5),
            ))
        fig.update_layout(yaxis_title="Tasa de fallo (%)", xaxis_title="Mes", height=400,
                           margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.2))
        st.plotly_chart(fig, use_container_width=True)

    with col_der:
        st.markdown("**Tasa de fallo por horario de visita**")
        tasa_horario = (df.groupby("horario_visita")["entrega_fallida"].mean() * 100).reindex(HORARIOS)
        fig2 = go.Figure(
            go.Bar(
                x=tasa_horario.index, y=tasa_horario.values,
                marker_color=[COLOR_AZUL, COLOR_NARANJA, COLOR_ROJO],
                text=[f"{v:.1f}%" for v in tasa_horario.values], textposition="outside",
            )
        )
        fig2.update_layout(yaxis_title="Tasa de fallo (%)", height=400, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("Los horarios de tarde-noche concentran mayor tasa de tiendas cerradas.")

    st.markdown("---")
    st.markdown("**Tasa de 'tienda cerrada' por día de la semana**")
    total_dia = df.groupby("dia_semana").size().reindex(ORDEN_DIAS).fillna(0)
    tienda_cerrada_dia = df[df["motivo_fallo"] == "tienda_cerrada"].groupby("dia_semana").size().reindex(ORDEN_DIAS).fillna(0)
    tasa_dia = np.where(total_dia > 0, tienda_cerrada_dia / total_dia * 100, 0)
    fig3 = go.Figure(
        go.Bar(x=ORDEN_DIAS, y=tasa_dia, marker_color=COLOR_NARANJA,
               text=[f"{v:.1f}%" for v in tasa_dia], textposition="outside")
    )
    fig3.update_layout(yaxis_title="Tasa de 'tienda cerrada' (%)", height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig3, use_container_width=True)
    st.caption("Permite identificar qué días conviene evitar o priorizar para optimizar el horario de visita.")


# ---------------------------------------------------------------------------
# PESTAÑA 4 — CLIENTES INACTIVOS
# ---------------------------------------------------------------------------
def render_clientes_inactivos(df: pd.DataFrame):
    st.markdown("#### Clientes inactivos que siguen recibiendo despachos")

    if df.empty:
        st.info("No hay datos para los filtros seleccionados.")
        return

    clientes_agg = df.groupby("cliente_id").agg(
        zona=("zona", "first"),
        dias_sin_entrega_exitosa=("dias_sin_entrega_exitosa", "max"),
        historial_cierres=("historial_cierres", "max"),
        total_pedidos_fallidos=("entrega_fallida", "sum"),
    ).reset_index()

    n_clientes_inactivos = clientes_agg.loc[clientes_agg["dias_sin_entrega_exitosa"] > 60, "cliente_id"].nunique()
    mes_actual = df["mes"].max()
    pedidos_a_inactivos_mes = int(((df["mes"] == mes_actual) & (~df["cliente_activo"])).sum())
    fallos_totales = int(df["entrega_fallida"].sum())
    fallos_inactivos = int((df["motivo_fallo"] == "cliente_inactivo").sum())
    pct_fallos_inactivos = (fallos_inactivos / fallos_totales * 100) if fallos_totales > 0 else 0.0

    k1, k2, k3 = st.columns(3)
    k1.metric("N° de clientes inactivos (>60 días sin entrega)", f"{n_clientes_inactivos:,}")
    k2.metric(f"Pedidos a clientes inactivos en {mes_actual}", f"{pedidos_a_inactivos_mes:,}")
    k3.metric("% de fallos atribuibles a clientes inactivos", f"{pct_fallos_inactivos:.1f}%")

    st.markdown("---")
    col_izq, col_der = st.columns([1.4, 1])

    with col_izq:
        st.markdown("**Top 20 clientes con más días sin entrega exitosa**")

        def recomendar(row):
            if row["dias_sin_entrega_exitosa"] > 90:
                return "Marcar inactivo"
            elif row["historial_cierres"] >= 3 and row["dias_sin_entrega_exitosa"] < 90:
                return "Cambiar horario"
            else:
                return "Llamar antes"

        top20 = clientes_agg.sort_values("dias_sin_entrega_exitosa", ascending=False).head(20).copy()
        top20["recomendacion"] = top20.apply(recomendar, axis=1)
        tabla = top20.rename(columns={
            "cliente_id": "Cliente", "zona": "Zona",
            "dias_sin_entrega_exitosa": "Días sin entrega exitosa",
            "historial_cierres": "Historial de cierres",
            "total_pedidos_fallidos": "Pedidos fallidos",
            "recomendacion": "Recomendación",
        })
        st.dataframe(tabla, use_container_width=True, hide_index=True)

    with col_der:
        st.markdown("**Días sin entrega vs. historial de cierres**")
        fig = px.scatter(
            clientes_agg, x="dias_sin_entrega_exitosa", y="historial_cierres", color="zona",
            category_orders={"zona": ZONAS}, color_discrete_map=ZONA_COLORS,
            labels={"dias_sin_entrega_exitosa": "Días sin entrega", "historial_cierres": "Historial de cierres", "zona": "Zona"},
        )
        fig.add_vline(x=60, line_dash="dash", line_color="gray")
        fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# PESTAÑA 5 — MODELO PREDICTIVO DE RIESGO
# ---------------------------------------------------------------------------
def render_modelo(df: pd.DataFrame):
    st.markdown("#### Modelo predictivo de riesgo de entrega fallida (Regresión Logística)")

    if len(df) < 30 or df["entrega_fallida"].nunique() < 2:
        st.warning("No hay suficientes datos (o suficiente variedad de clases) en el filtro actual para entrenar el modelo. Ajuste los filtros.")
        return

    df = df.copy()
    df["horario_manana"] = (df["horario_visita"] == "Mañana").astype(int)

    features = ["zona_peligrosa", "cliente_activo", "historial_cierres", "horario_manana", "intento_numero"]
    etiquetas_features = {
        "zona_peligrosa": "Zona peligrosa", "cliente_activo": "Cliente activo",
        "historial_cierres": "Historial de cierres", "horario_manana": "Horario mañana",
        "intento_numero": "N° de intento",
    }
    X = df[features].astype(int)
    y = df["entrega_fallida"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    modelo = LogisticRegression()
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    col_izq, col_der = st.columns(2)

    with col_izq:
        st.markdown("**Matriz de confusión**")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Entregado", "Fallido"], yticklabels=["Entregado", "Fallido"],
        )
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        st.pyplot(fig)
        plt.close(fig)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{acc*100:.1f}%")
        m2.metric("Precision", f"{prec*100:.1f}%")
        m3.metric("Recall", f"{rec*100:.1f}%")
        m4.metric("F1-Score", f"{f1*100:.1f}%")

    with col_der:
        st.markdown("**Importancia de variables (coeficientes)**")
        coefs = pd.Series(modelo.coef_[0], index=features).rename(index=etiquetas_features).sort_values()
        colores = [COLOR_ROJO if c > 0 else COLOR_VERDE for c in coefs.values]
        fig2 = go.Figure(go.Bar(x=coefs.values, y=coefs.index, orientation="h", marker_color=colores))
        fig2.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Coeficiente")
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("🔴 aumenta el riesgo de fallo · 🟢 lo reduce")

        st.markdown("**Top 15 pedidos con mayor riesgo de fallo**")
        df_riesgo = df.copy()
        df_riesgo["probabilidad_fallo"] = modelo.predict_proba(df_riesgo[features].astype(int))[:, 1]

        def recomendar_predespacho(row):
            if row["probabilidad_fallo"] > 0.70 and row["zona_peligrosa"]:
                return "⛔ No despachar — zona peligrosa"
            elif row["probabilidad_fallo"] > 0.70 and not row["cliente_activo"]:
                return "📞 Llamar al cliente antes de salir"
            elif row["probabilidad_fallo"] > 0.50:
                return "⚠️ Verificar disponibilidad"
            else:
                return "✅ Despachar normal"

        df_riesgo["recomendacion_predespacho"] = df_riesgo.apply(recomendar_predespacho, axis=1)
        top15 = df_riesgo.sort_values("probabilidad_fallo", ascending=False).head(15)
        tabla = pd.DataFrame({
            "Cliente": top15["cliente_id"],
            "Zona": top15["zona"],
            "Zona peligrosa": np.where(top15["zona_peligrosa"], "Sí", "No"),
            "Días sin entrega": top15["dias_sin_entrega_exitosa"],
            "Horario": top15["horario_visita"],
            "Probabilidad de fallo": (top15["probabilidad_fallo"] * 100).round(1).astype(str) + "%",
            "Recomendación pre-despacho": top15["recomendacion_predespacho"],
        })
        st.dataframe(tabla, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PESTAÑA 6 — DATOS Y CÓDIGO
# ---------------------------------------------------------------------------
def render_datos(df: pd.DataFrame):
    st.markdown("#### Dataset y resumen estadístico")
    col_izq, col_der = st.columns(2)

    with col_izq:
        st.markdown("**Primeros 50 registros**")
        st.dataframe(df.head(50), use_container_width=True, hide_index=True)
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Descargar dataset completo (CSV)", data=csv,
            file_name="hiperstock_pedidos.csv", mime="text/csv", use_container_width=True,
        )

    with col_der:
        st.markdown("**Resumen estadístico**")
        cols_numericas = [
            "zona_peligrosa", "cliente_activo", "historial_cierres",
            "dias_sin_entrega_exitosa", "intento_numero", "entrega_fallida",
        ]
        st.dataframe(df[cols_numericas].astype(float).describe().round(2), use_container_width=True)

        st.markdown(
            """
**Flujo de análisis aplicado (Fase 3 MIKE2.0):**

1. **Definición** — objetivo: reducir las entregas fallidas y los viajes en
   vano causados por zonas de acceso restringido, tiendas cerradas y
   clientes inactivos que permanecen en la ruta.
2. **Recopilación** — integración simulada de pedidos/facturación (SFE-CRM),
   hojas de ruta (zona, conductor, horario, intento) e historial de cliente.
3. **Limpieza y filtrado** — estandarización de zona e historial de cierres,
   marcado de clientes inactivos, filtrado a los últimos 12 meses.
4. **Procesamiento** — análisis por zona y conductor, diagrama de Pareto de
   causas, evolución temporal por horario, seguimiento de clientes inactivos
   y modelo predictivo (regresión logística) de riesgo antes del despacho.
5. **Documentación** — los hallazgos alimentan el log de no conformidades,
   el Comité de Gobierno de Datos y el informe ejecutivo mensual.
            """
        )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Hiperstock — Calidad de Datos",
        page_icon="📦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    df = generar_datos()
    df_filtrado, filtros = render_sidebar(df)
    df_prev = obtener_periodo_anterior(df, filtros)

    # --- Sección 1: Encabezado ---
    st.title("Sistema de Análisis de Calidad de Datos — Hiperstock Cía. Ltda.")
    st.markdown(
        f'<p style="color:{COLOR_NARANJA}; font-weight:600; margin-top:-10px;">'
        "Fase 3 MIKE2.0 · Solución de Ciencia de Datos · ISO/IEC 20000-1</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    render_preguntas()
    st.write("")

    # --- Sección 2: KPIs ---
    kpis_actuales = calcular_kpis(df_filtrado)
    kpis_previos = calcular_kpis(df_prev) if not df_prev.empty else None
    render_kpis(kpis_actuales, kpis_previos)
    st.write("")

    # --- Sección 3: Pestañas del análisis ---
    tabs = st.tabs([
        "📊 Análisis por Zona y Conductor",
        "🔍 Análisis de Causas (Pareto)",
        "📈 Evolución Temporal",
        "👥 Clientes Inactivos",
        "🤖 Modelo Predictivo",
        "📋 Datos y Código",
    ])

    with tabs[0]:
        render_analisis_zona_conductor(df_filtrado)
    with tabs[1]:
        render_pareto(df_filtrado)
    with tabs[2]:
        render_temporal(df_filtrado)
    with tabs[3]:
        render_clientes_inactivos(df_filtrado)
    with tabs[4]:
        render_modelo(df_filtrado)
    with tabs[5]:
        render_datos(df_filtrado)

    # --- Sección 4: Pie de página ---
    st.divider()
    st.markdown(
        """
        <p style="text-align:center; color:gray; font-size:0.85rem;">
        Desarrollado como parte del CAE#17 — Gestión de Calidad de TI | UTMACH 2026-E1 |
        Aplicación de ISO/IEC 20000-1 y MIKE2.0 a Hiperstock Cía. Ltda.
        </p>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
