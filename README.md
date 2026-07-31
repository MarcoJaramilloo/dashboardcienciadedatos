# Dashboard de Calidad de Datos — Hiperstock Cía. Ltda.

Proyecto CAE#17 — Gestión de Calidad de TI — UTMACH 2026-E1
Fase 3 MIKE2.0: Solución de Ciencia de Datos · Aplicación de ISO/IEC 20000-1 y MIKE2.0

## 1. Descripción

Aplicación web interactiva construida con **Streamlit** que analiza (con datos
sintéticos autogenerados, sin archivos externos) la calidad de los datos de
pedidos de Hiperstock Cía. Ltda. y su relación con las entregas fallidas y las
notas de crédito. Incluye análisis descriptivo, diagrama de Pareto de causas,
evolución temporal de KPIs, correlación entre calidad del dato y resultado de
entrega, y un modelo predictivo (regresión logística) que estima el riesgo de
fallo de un pedido antes del despacho.

Todo el dataset se genera internamente con `numpy`/`pandas` usando una semilla
fija (`seed=42`), por lo que no se requiere ningún CSV ni base de datos externa:
basta con ejecutar `streamlit run app.py`.

## 2. Cómo correr localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

La aplicación se abrirá automáticamente en `http://localhost:8501`.

## 3. Cómo deployar gratis en Streamlit Community Cloud

1. Sube este repositorio a GitHub (debe incluir al menos `app.py` y
   `requirements.txt` en la raíz).
2. Ve a [share.streamlit.io](https://share.streamlit.io) e inicia sesión con
   tu cuenta de GitHub.
3. Haz clic en **"New app"**, selecciona el repositorio, la rama (`main`) y
   el archivo principal (`app.py`).
4. Haz clic en **"Deploy"**. Streamlit instalará las dependencias de
   `requirements.txt` automáticamente.
5. El enlace público quedará con un formato similar a:
   `https://[usuario]-[repo]-app-[hash].streamlit.app`

No se necesita ninguna configuración adicional, variable de entorno ni base
de datos: la app genera sus propios datos al iniciar.

## 4. Capturas sugeridas para el informe

| Figura sugerida en el informe | Dónde capturarla en la app |
|---|---|
| Vista general del dashboard y KPIs | Parte superior de la página (Encabezado + tarjetas KPI) |
| Tasa de entregas fallidas por zona | Pestaña **📊 Análisis Descriptivo** (gráfico izquierdo) |
| Tasa de fallo por tipo de cliente y zona | Pestaña **📊 Análisis Descriptivo** (gráfico derecho) |
| Diagrama de Pareto de causas de fallo | Pestaña **🔍 Análisis de Causas (Pareto)** |
| Evolución mensual de la tasa de fallo y RUC inválido | Pestaña **📈 Evolución Temporal** (gráfico superior) |
| Tasa de fallo mensual por conductor | Pestaña **📈 Evolución Temporal** (small multiples) |
| Mapa de calor de correlación | Pestaña **🔗 Correlación y Calidad del Dato** (izquierda) |
| % dato correcto/incorrecto por resultado de entrega | Pestaña **🔗 Correlación y Calidad del Dato** (derecha) |
| Matriz de confusión y métricas del modelo | Pestaña **🤖 Modelo Predictivo** (izquierda) |
| Importancia de variables y Top 15 pedidos de riesgo | Pestaña **🤖 Modelo Predictivo** (derecha) |
| Vista de datos crudos y estadísticas descriptivas | Pestaña **📋 Datos y Código** |

## 5. Estructura del proyecto

```
app.py            # Aplicación Streamlit completa (datos, KPIs, gráficos, modelo)
requirements.txt  # Dependencias para ejecución local y deploy en Streamlit Cloud
README.md         # Este archivo
```
