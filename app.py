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
COLOR_GRIS = "#6B7280"
COLOR_PARETO_BARRA = "#4472C4"

ZONAS = ["Norte", "Sur", "Centro", "Periférica"]
CONDUCTORES = [f"C{str(i).zfill(3)}" for i in range(1, 7)]
MOTIVOS = ["dato_incorrecto", "negocio_cerrado", "cliente_ausente", "direccion_no_encontrada", "otro"]
MOTIVOS_PROBS = [0.45, 0.25, 0.15, 0.10, 0.05]


# ---------------------------------------------------------------------------
# GENERACIÓN DE DATOS SINTÉTICOS (Fase 2 - Recopilación, simulada)
# ---------------------------------------------------------------------------
@st.cache_data
def generar_datos(n_pedidos: int = 800, semilla: int = 42) -> pd.DataFrame:
    """Genera un dataset sintético de pedidos de Hiperstock Cía. Ltda.

    Reproduce, de forma simulada, la estructura de datos descrita en la
    sección 12.8 del informe (integración de SFE-CRM + hojas de ruta),
    con una tasa de fallo condicionada a la calidad del dato (RUC y
    dirección) tal como se documenta en el Gap Analysis del proyecto.
    """
    rng = np.random.default_rng(semilla)

    fecha_fin = pd.Timestamp.today().normalize()
    fecha_inicio = fecha_fin - pd.DateOffset(months=12)
    dias_totales = (fecha_fin - fecha_inicio).days
    offsets = rng.integers(0, dias_totales, n_pedidos)
    fechas = fecha_inicio + pd.to_timedelta(offsets, unit="D")

    zona = rng.choice(ZONAS, size=n_pedidos, p=[0.25, 0.25, 0.25, 0.25])
    conductor = rng.choice(CONDUCTORES, size=n_pedidos)
    tipo_cliente = rng.choice(["Nuevo", "Recurrente"], size=n_pedidos, p=[0.40, 0.60])

    ruc_invalido = rng.random(n_pedidos) < 0.18
    direccion_incompleta = rng.random(n_pedidos) < 0.22
    ruc_valido = ~ruc_invalido
    direccion_completa = ~direccion_incompleta

    # Lógica de fallo de entrega condicionada a la calidad del dato
    prob_fallo = np.where(
        ruc_invalido & direccion_incompleta,
        0.75,
        np.where(ruc_invalido | direccion_incompleta, 0.55, 0.12),
    )
    entrega_fallida = (rng.random(n_pedidos) < prob_fallo).astype(int)

    # Motivo de fallo: solo aplica a pedidos con entrega fallida
    motivo_fallo = np.array([None] * n_pedidos, dtype=object)
    idx_fallidos = np.where(entrega_fallida == 1)[0]
    motivo_fallo[idx_fallidos] = rng.choice(MOTIVOS, size=len(idx_fallidos), p=MOTIVOS_PROBS)

    # Nota de crédito: 30% de las entregas fallidas
    nota_credito = np.zeros(n_pedidos, dtype=bool)
    nota_credito[idx_fallidos] = rng.random(len(idx_fallidos)) < 0.30

    df = pd.DataFrame(
        {
            "numero_pedido": [f"PED-{100000 + i}" for i in range(n_pedidos)],
            "fecha_pedido": fechas,
            "zona": zona,
            "conductor": conductor,
            "tipo_cliente": tipo_cliente,
            "cliente_nuevo": tipo_cliente == "Nuevo",
            "ruc_valido": ruc_valido,
            "direccion_completa": direccion_completa,
            "entrega_fallida": entrega_fallida,
            "resultado_entrega": np.where(entrega_fallida == 1, "Fallido", "Entregado"),
            "motivo_fallo": motivo_fallo,
            "nota_credito": nota_credito,
        }
    ).sort_values("fecha_pedido").reset_index(drop=True)

    df["mes"] = df["fecha_pedido"].dt.to_period("M").astype(str)
    return df


# ---------------------------------------------------------------------------
# FILTROS (SIDEBAR)
# ---------------------------------------------------------------------------
def render_sidebar(df: pd.DataFrame):
    """Renderiza la barra lateral con los filtros interactivos y devuelve
    el DataFrame filtrado junto con la ventana de fechas seleccionada."""
    st.sidebar.markdown(
        f"""
        <div style="background-color:{COLOR_AZUL}; padding:14px; border-radius:8px; margin-bottom:14px;">
            <h3 style="color:white; margin:0; font-size:1.05rem;">📦 Dashboard de Calidad de Datos</h3>
            <p style="color:#D8DEE9; margin:0; font-size:0.85rem;">Hiperstock Cía. Ltda.</p>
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

    if st.sidebar.button("🔄 Restablecer filtros", use_container_width=True):
        for k in ["flt_fecha", "flt_zona", "flt_cliente", "flt_conductor"]:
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

    mask = (
        (df["fecha_pedido"].dt.date >= f_inicio)
        & (df["fecha_pedido"].dt.date <= f_fin)
        & (df["zona"].isin(zona_sel))
        & (df["tipo_cliente"].isin(cliente_sel))
        & (df["conductor"].isin(conductor_sel))
    )
    df_filtrado = df.loc[mask].copy()

    filtros = {
        "f_inicio": f_inicio,
        "f_fin": f_fin,
        "zona_sel": zona_sel,
        "cliente_sel": cliente_sel,
        "conductor_sel": conductor_sel,
    }
    return df_filtrado, filtros


def obtener_periodo_anterior(df: pd.DataFrame, filtros: dict) -> pd.DataFrame:
    """Construye el subconjunto del período inmediatamente anterior (misma
    duración y mismos filtros categóricos) para calcular deltas de KPI."""
    duracion = (filtros["f_fin"] - filtros["f_inicio"]).days + 1
    f_fin_prev = filtros["f_inicio"] - pd.Timedelta(days=1)
    f_inicio_prev = f_fin_prev - pd.Timedelta(days=duracion - 1)

    mask = (
        (df["fecha_pedido"].dt.date >= f_inicio_prev)
        & (df["fecha_pedido"].dt.date <= f_fin_prev)
        & (df["zona"].isin(filtros["zona_sel"]))
        & (df["tipo_cliente"].isin(filtros["cliente_sel"]))
        & (df["conductor"].isin(filtros["conductor_sel"]))
    )
    return df.loc[mask].copy()


# ---------------------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------------------
def calcular_kpis(df: pd.DataFrame) -> dict:
    """Calcula las métricas clave (KPIs) de calidad de datos y entregas."""
    total = len(df)
    if total == 0:
        return {"total_pedidos": 0, "tasa_fallo": 0.0, "tasa_ruc_invalido": 0.0,
                "tasa_direccion_incompleta": 0.0, "notas_credito": 0}
    return {
        "total_pedidos": total,
        "tasa_fallo": df["entrega_fallida"].mean() * 100,
        "tasa_ruc_invalido": (~df["ruc_valido"]).mean() * 100,
        "tasa_direccion_incompleta": (~df["direccion_completa"]).mean() * 100,
        "notas_credito": int(df["nota_credito"].sum()),
    }


def _tarjeta_kpi(col, titulo, valor_str, delta, invertir_bueno, color_fondo):
    """Renderiza una tarjeta KPI con HTML/CSS inline (fondo coloreado)."""
    if delta is None:
        delta_html = '<span style="color:#D8DEE9; font-size:0.8rem;">sin período previo</span>'
    else:
        sube = delta > 0
        # Si "invertir_bueno" es True, subir es malo (rojo) y bajar es bueno (verde)
        if invertir_bueno:
            color_delta = "#FF6B6B" if sube else "#7CE38B"
        else:
            color_delta = "#7CE38B" if sube else "#FF6B6B"
        flecha = "▲" if sube else ("▼" if delta < 0 else "►")
        delta_html = f'<span style="color:{color_delta}; font-size:0.85rem; font-weight:600;">{flecha} {abs(delta):.1f}</span>'

    with col:
        st.markdown(
            f"""
            <div style="background-color:{color_fondo}; padding:16px 12px; border-radius:10px; min-height:118px;">
                <p style="color:#E5E7EB; margin:0; font-size:0.8rem; font-weight:500;">{titulo}</p>
                <p style="color:white; margin:4px 0 2px 0; font-size:1.7rem; font-weight:700;">{valor_str}</p>
                {delta_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_kpis(kpis: dict, kpis_prev: dict | None = None):
    """Renderiza las 5 tarjetas de KPI en columnas."""
    cols = st.columns(5)
    prev = kpis_prev or {}

    color_fallo = COLOR_ROJO if kpis["tasa_fallo"] > 25 else COLOR_VERDE

    _tarjeta_kpi(
        cols[0], "Total Pedidos", f"{kpis['total_pedidos']:,}",
        (kpis["total_pedidos"] - prev.get("total_pedidos")) if kpis_prev else None,
        invertir_bueno=False, color_fondo=COLOR_AZUL,
    )
    _tarjeta_kpi(
        cols[1], "Tasa de Entregas Fallidas", f"{kpis['tasa_fallo']:.1f}%",
        (kpis["tasa_fallo"] - prev.get("tasa_fallo")) if kpis_prev else None,
        invertir_bueno=True, color_fondo=color_fallo,
    )
    _tarjeta_kpi(
        cols[2], "Tasa de RUC Inválidos", f"{kpis['tasa_ruc_invalido']:.1f}%",
        (kpis["tasa_ruc_invalido"] - prev.get("tasa_ruc_invalido")) if kpis_prev else None,
        invertir_bueno=True, color_fondo=COLOR_NARANJA,
    )
    _tarjeta_kpi(
        cols[3], "Tasa de Direcciones Incompletas", f"{kpis['tasa_direccion_incompleta']:.1f}%",
        (kpis["tasa_direccion_incompleta"] - prev.get("tasa_direccion_incompleta")) if kpis_prev else None,
        invertir_bueno=True, color_fondo=COLOR_AZUL,
    )
    _tarjeta_kpi(
        cols[4], "Notas de Crédito Emitidas", f"{kpis['notas_credito']:,}",
        (kpis["notas_credito"] - prev.get("notas_credito")) if kpis_prev else None,
        invertir_bueno=True, color_fondo=COLOR_NARANJA,
    )


# ---------------------------------------------------------------------------
# PESTAÑA 1 — ANÁLISIS DESCRIPTIVO
# ---------------------------------------------------------------------------
def render_analisis_descriptivo(df: pd.DataFrame):
    st.markdown("#### Tasa de entregas fallidas por dimensión operativa")
    col_izq, col_der = st.columns(2)

    with col_izq:
        st.markdown("**Tasa de fallo por zona**")
        if df.empty:
            st.info("No hay datos para los filtros seleccionados.")
        else:
            tasa_zona = (
                df.groupby("zona")["entrega_fallida"].mean().reindex(ZONAS).fillna(0).sort_values() * 100
            )
            colores = [
                COLOR_ROJO if v > 35 else (COLOR_NARANJA if v >= 20 else COLOR_VERDE)
                for v in tasa_zona.values
            ]
            fig = go.Figure(
                go.Bar(
                    x=tasa_zona.values,
                    y=tasa_zona.index,
                    orientation="h",
                    marker_color=colores,
                    text=[f"{v:.1f}%" for v in tasa_zona.values],
                    textposition="outside",
                )
            )
            fig.update_layout(
                xaxis_title="Tasa de fallo (%)", yaxis_title="Zona",
                height=380, margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("🔴 >35% riesgo alto · 🟠 20–35% riesgo medio · 🟢 <20% riesgo bajo")

    with col_der:
        st.markdown("**Tasa de fallo por tipo de cliente y zona**")
        if df.empty:
            st.info("No hay datos para los filtros seleccionados.")
        else:
            agg = (
                df.groupby(["zona", "tipo_cliente"])["entrega_fallida"]
                .mean()
                .mul(100)
                .reset_index(name="tasa_fallo")
            )
            fig = px.bar(
                agg, x="zona", y="tasa_fallo", color="tipo_cliente", barmode="group",
                category_orders={"zona": ZONAS},
                color_discrete_map={"Nuevo": COLOR_NARANJA, "Recurrente": COLOR_AZUL},
                labels={"tasa_fallo": "Tasa de fallo (%)", "zona": "Zona", "tipo_cliente": "Tipo de cliente"},
            )
            fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), legend_title_text="")
            st.plotly_chart(fig, use_container_width=True)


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

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=causas.index, y=causas.values, name="Frecuencia", marker_color=COLOR_PARETO_BARRA),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=causas.index, y=acumulado.values, name="% Acumulado",
            mode="lines+markers", line=dict(color=COLOR_ROJO, width=3), marker=dict(size=8),
        ),
        secondary_y=True,
    )
    fig.add_hline(y=80, line_dash="dash", line_color="gray", secondary_y=True,
                  annotation_text="80%", annotation_position="right")
    fig.update_yaxes(title_text="Frecuencia (pedidos)", secondary_y=False)
    fig.update_yaxes(title_text="% acumulado", range=[0, 105], secondary_y=True)
    fig.update_layout(height=440, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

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
# PESTAÑA 3 — EVOLUCIÓN TEMPORAL
# ---------------------------------------------------------------------------
def render_temporal(df: pd.DataFrame):
    st.markdown("#### Evolución mensual de KPIs")
    if df.empty:
        st.info("No hay datos para los filtros seleccionados.")
        return

    mensual = (
        df.groupby("mes")
        .agg(tasa_fallo=("entrega_fallida", "mean"), tasa_ruc_invalido=("ruc_valido", lambda s: (~s).mean()))
        .reset_index()
        .sort_values("mes")
    )
    mensual["tasa_fallo"] *= 100
    mensual["tasa_ruc_invalido"] *= 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=mensual["mes"], y=mensual["tasa_fallo"], mode="lines+markers",
                              name="Tasa de fallo", line=dict(color=COLOR_ROJO, width=3)))
    fig.add_trace(go.Scatter(x=mensual["mes"], y=mensual["tasa_ruc_invalido"], mode="lines+markers",
                              name="Tasa RUC inválido", line=dict(color=COLOR_AZUL, width=3, dash="dot")))
    fig.update_layout(
        yaxis_title="Tasa (%)", xaxis_title="Mes", height=380,
        margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.15),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Tasa de fallo mensual por conductor")
    fig2 = make_subplots(rows=2, cols=3, subplot_titles=CONDUCTORES, shared_yaxes=True)
    for i, cond in enumerate(CONDUCTORES):
        fila, col = divmod(i, 3)
        sub = df[df["conductor"] == cond].groupby("mes")["entrega_fallida"].mean().mul(100).reset_index().sort_values("mes")
        fig2.add_trace(
            go.Scatter(x=sub["mes"], y=sub["entrega_fallida"], mode="lines+markers",
                       line=dict(color=COLOR_NARANJA, width=2), showlegend=False),
            row=fila + 1, col=col + 1,
        )
    fig2.update_layout(height=480, margin=dict(l=10, r=10, t=40, b=10))
    fig2.update_yaxes(title_text="Tasa fallo (%)", col=1)
    fig2.update_xaxes(tickangle=45)
    st.plotly_chart(fig2, use_container_width=True)


# ---------------------------------------------------------------------------
# PESTAÑA 4 — CORRELACIÓN Y CALIDAD DEL DATO
# ---------------------------------------------------------------------------
def render_correlacion(df: pd.DataFrame):
    st.markdown("#### Relación entre calidad del dato y resultado de entrega")
    col_izq, col_der = st.columns(2)

    if df.empty:
        st.info("No hay datos para los filtros seleccionados.")
        return

    with col_izq:
        st.markdown("**Mapa de calor de correlación**")
        vars_calidad = df[["ruc_valido", "direccion_completa", "cliente_nuevo", "entrega_fallida"]].astype(int)
        corr = vars_calidad.corr()
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1, ax=ax, fmt=".2f")
        ax.set_title("Correlación: calidad del dato vs. entrega fallida")
        st.pyplot(fig)
        plt.close(fig)

    with col_der:
        st.markdown("**% de pedidos con dato correcto vs incorrecto por resultado de entrega**")
        df_tmp = df.copy()
        df_tmp["calidad_dato"] = np.where(
            df_tmp["ruc_valido"] & df_tmp["direccion_completa"], "Dato correcto", "Dato incorrecto"
        )
        agg = (
            df_tmp.groupby(["resultado_entrega", "calidad_dato"]).size().reset_index(name="n")
        )
        agg["pct"] = agg.groupby("resultado_entrega")["n"].transform(lambda s: s / s.sum() * 100)
        fig = px.bar(
            agg, x="resultado_entrega", y="pct", color="calidad_dato", barmode="group",
            color_discrete_map={"Dato correcto": COLOR_VERDE, "Dato incorrecto": COLOR_ROJO},
            labels={"pct": "% de pedidos", "resultado_entrega": "Resultado de entrega", "calidad_dato": ""},
        )
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, use_container_width=True)

        tasa_fallo_ruc_invalido = df.loc[~df["ruc_valido"], "entrega_fallida"].mean()
        tasa_fallo_ruc_valido = df.loc[df["ruc_valido"], "entrega_fallida"].mean()
        if tasa_fallo_ruc_valido and tasa_fallo_ruc_valido > 0:
            veces = tasa_fallo_ruc_invalido / tasa_fallo_ruc_valido
            st.info(
                f"📌 Los pedidos con **RUC inválido** tienen **{veces:.1f} veces** más probabilidad "
                f"de resultar en entrega fallida que los pedidos con RUC válido "
                f"({tasa_fallo_ruc_invalido*100:.1f}% vs. {tasa_fallo_ruc_valido*100:.1f}%)."
            )


# ---------------------------------------------------------------------------
# PESTAÑA 5 — MODELO PREDICTIVO
# ---------------------------------------------------------------------------
def render_modelo(df: pd.DataFrame):
    st.markdown("#### Modelo predictivo de riesgo de entrega fallida (Regresión Logística)")

    if len(df) < 30 or df["entrega_fallida"].nunique() < 2:
        st.warning("No hay suficientes datos (o suficiente variedad de clases) en el filtro actual para entrenar el modelo. Ajuste los filtros.")
        return

    features = ["ruc_valido", "direccion_completa", "cliente_nuevo"]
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
        coefs = pd.Series(modelo.coef_[0], index=features).sort_values()
        colores = [COLOR_ROJO if c > 0 else COLOR_VERDE for c in coefs.values]
        fig2 = go.Figure(go.Bar(x=coefs.values, y=coefs.index, orientation="h", marker_color=colores))
        fig2.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Coeficiente")
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("🔴 aumenta el riesgo de fallo · 🟢 lo reduce")

        st.markdown("**Top 15 pedidos con mayor riesgo de fallo**")
        df_riesgo = df.copy()
        df_riesgo["probabilidad_fallo"] = modelo.predict_proba(df_riesgo[features].astype(int))[:, 1]
        top15 = df_riesgo.sort_values("probabilidad_fallo", ascending=False).head(15)
        tabla = pd.DataFrame({
            "Pedido": top15["numero_pedido"],
            "Zona": top15["zona"],
            "Conductor": top15["conductor"],
            "RUC inválido": np.where(~top15["ruc_valido"], "Sí", "No"),
            "Dirección incompleta": np.where(~top15["direccion_completa"], "Sí", "No"),
            "Probabilidad de fallo": (top15["probabilidad_fallo"] * 100).round(1).astype(str) + "%",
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
        cols_numericas = ["ruc_valido", "direccion_completa", "cliente_nuevo", "entrega_fallida", "nota_credito"]
        st.dataframe(df[cols_numericas].astype(int).describe().round(2), use_container_width=True)

        st.markdown(
            """
**Flujo de análisis aplicado (Fase 3 MIKE2.0):**

1. **Definición** — objetivo: reducir la tasa de entregas fallidas y notas de
   crédito por error de datos, identificando sus causas principales.
2. **Recopilación** — integración simulada de pedidos/facturación (SFE-CRM) y
   hojas de ruta (zona, conductor, resultado de entrega).
3. **Limpieza y filtrado** — estandarización de RUC y dirección, marcado de
   datos incompletos, filtrado a los últimos 12 meses.
4. **Procesamiento** — análisis descriptivo, diagrama de Pareto de causas,
   correlación calidad-de-dato vs. entrega fallida, y modelo predictivo
   (regresión logística) de riesgo de fallo antes del despacho.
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

    # --- Sección 2: KPIs ---
    kpis_actuales = calcular_kpis(df_filtrado)
    kpis_previos = calcular_kpis(df_prev) if not df_prev.empty else None
    render_kpis(kpis_actuales, kpis_previos)
    st.write("")

    # --- Sección 3: Pestañas del análisis ---
    tabs = st.tabs([
        "📊 Análisis Descriptivo",
        "🔍 Análisis de Causas (Pareto)",
        "📈 Evolución Temporal",
        "🔗 Correlación y Calidad del Dato",
        "🤖 Modelo Predictivo",
        "📋 Datos y Código",
    ])

    with tabs[0]:
        render_analisis_descriptivo(df_filtrado)
    with tabs[1]:
        render_pareto(df_filtrado)
    with tabs[2]:
        render_temporal(df_filtrado)
    with tabs[3]:
        render_correlacion(df_filtrado)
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
