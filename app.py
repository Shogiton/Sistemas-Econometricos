from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, html, dcc, Input, Output, State, dash_table
from econometric_engine import LondonHedonicEngine

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "London.csv"

engine = LondonHedonicEngine.from_csv(DATA_PATH).fit()
SUMMARY = engine.summary()
DIAG = engine.diagnostics()
VALIDATION = engine.validation()

COLORS = {
    "navy": "#101d32", "blue": "#4d7cff", "green": "#1c9b79",
    "gold": "#d79b36", "ink": "#17243a", "muted": "#718096",
    "line": "#e7ecf3", "bg": "#f4f6fa"
}

def money(v):
    return f"£{v:,.0f}"

def metric(label, value, note=""):
    return html.Div([
        html.Div(label, className="metric-label"),
        html.Div(value, className="metric-value"),
        html.Div(note, className="metric-note")
    ], className="metric-card")

def section_header(kicker, title, subtitle=None):
    children = [html.Div(kicker, className="eyebrow"), html.H2(title, className="section-title")]
    if subtitle:
        children.append(html.P(subtitle, className="section-subtitle"))
    return html.Div(children, className="section-header")

def make_table(rows, columns=None):
    return dash_table.DataTable(
        data=rows,
        columns=columns or [{"name": k, "id": k} for k in (rows[0].keys() if rows else [])],
        style_table={"overflowX": "auto"},
        style_header={"backgroundColor": "#eef2f8", "fontWeight": "700", "color": "#27364d", "border": "none"},
        style_cell={"padding": "11px 13px", "fontFamily": "DM Sans, Arial", "fontSize": "12px",
                    "textAlign": "left", "border": "none", "borderBottom": "1px solid #edf0f5",
                    "whiteSpace": "normal", "height": "auto", "minWidth": "90px"},
        style_data={"backgroundColor": "white", "color": "#27364d"},
        page_size=10
    )

def model_comparison_rows():
    rows = []
    for name in ("M1", "M2", "M3"):
        m = SUMMARY["models"][name]
        rows.append({
            "Modelo": name,
            "Variable dependiente": "log(Price)" if name == "M3" else "Price (£)",
            "Observaciones": f'{m["n"]:,}',
            "R²": f'{m["r_squared"]:.4f}',
            "R² ajustado": f'{m["r_squared_adjusted"]:.4f}',
            "RMSE (escala del modelo)": f'{m["rmse_model_scale"]:,.4f}',
            "AIC": f'{m["aic"]:,.2f}',
            "BIC": f'{m["bic"]:,.2f}'
        })
    return rows

def coefficient_rows():
    rows = []
    labels = {"const": "Constante", "area_in_sq_ft": "Área (sq ft)",
              "no_of_bedrooms": "Dormitorios", "log_area": "log(Área)",
              "log_bedrooms": "log(Dormitorios)"}
    for model_name in ("M1", "M2", "M3"):
        model = SUMMARY["models"][model_name]
        for key, coef in model["coefficients"].items():
            rows.append({
                "Modelo": model_name,
                "Término": labels.get(key, key),
                "Coeficiente": f"{coef:,.6f}",
                "Error estándar HC1": f'{model["standard_errors_HC1"][key]:,.6f}',
                "p-valor HC1": f'{model["pvalues_HC1"][key]:.6g}'
            })
    return rows

def diagnostic_rows():
    rows = []
    for name in ("M1", "M2", "M3"):
        d = DIAG[name]
        bp = d["breusch_pagan"]
        jb = d["jarque_bera"]
        vif_text = ", ".join(f"{k}: {v:.3f}" for k, v in d["VIF"].items()) or "No aplica"
        rows.append({
            "Modelo": name,
            "VIF": vif_text,
            "Durbin-Watson": f'{d["durbin_watson"]:.4f}',
            "Jarque-Bera": f'{jb["statistic"]:,.3f}',
            "p-valor JB": f'{jb["p_value"]:.4g}',
            "Breusch-Pagan LM": f'{bp["LM_statistic"]:,.3f}',
            "p-valor BP": f'{bp["LM_p_value"]:.4g}'
        })
    return rows

def validation_rows():
    rows = []
    for name in ("M1", "M2"):
        v = VALIDATION["models"][name]
        rows.append({"Modelo": name, "Método": "OLS", "MAE (£)": money(v["MAE_GBP"]),
                     "RMSE (£)": money(v["RMSE_GBP"]), "R² en precios": f'{v["R2_level"]:.4f}'})
    m3 = VALIDATION["models"]["M3"]
    for method, key in [("Duan Smearing", "duan_smearing"), ("Lognormal", "lognormal_correction")]:
        v = m3[key]
        rows.append({"Modelo": "M3", "Método": method, "MAE (£)": money(v["MAE_GBP"]),
                     "RMSE (£)": money(v["RMSE_GBP"]), "R² en precios": f'{v["R2_level"]:.4f}'})
    return rows


def chart_layout(fig, height=360):
    fig.update_layout(
        height=height, paper_bgcolor="white", plot_bgcolor="white",
        font={"family": "DM Sans, Arial", "color": COLORS["ink"], "size": 11},
        margin={"l": 48, "r": 22, "t": 26, "b": 48},
        hoverlabel={"bgcolor": "#101d32", "font_color": "white"},
        legend={"orientation": "h", "y": 1.12, "x": 0}
    )
    fig.update_xaxes(showgrid=True, gridcolor="#edf0f5", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#edf0f5", zeroline=False)
    return fig


def make_scatter_area_price():
    d = engine.data
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d["area_in_sq_ft"], y=d["price"], mode="markers", name="Viviendas",
        marker={"size": 6, "opacity": .48, "color": COLORS["blue"]},
        hovertemplate="Área: %{x:,.0f} sq ft<br>Precio: £%{y:,.0f}<extra></extra>"
    ))
    model = engine.models["M1"]
    xs = np.linspace(d.area_in_sq_ft.min(), d.area_in_sq_ft.max(), 120)
    ys = model.params["const"] + model.params["area_in_sq_ft"] * xs
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Ajuste M1", line={"color": COLORS["gold"], "width": 3}))
    fig.update_layout(title="Precio y superficie construida", xaxis_title="Área (sq ft)", yaxis_title="Precio (£)")
    return chart_layout(fig, 390)


def make_correlation_heatmap():
    cols = ["price", "area_in_sq_ft", "no_of_bedrooms"]
    labels = ["Precio", "Área", "Dormitorios"]
    corr = engine.data[cols].corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=labels, y=labels, zmin=0, zmax=1, colorscale="RdBu",
        reversescale=True, text=np.round(corr.values, 3), texttemplate="%{text:.3f}",
        hovertemplate="%{y} / %{x}: %{z:.3f}<extra></extra>"
    ))
    fig.update_layout(title="Matriz de correlaciones de Pearson")
    return chart_layout(fig, 350)


def make_residual_fitted():
    model = engine.models["M2"]
    fig = go.Figure(go.Scatter(
        x=np.asarray(model.fittedvalues), y=np.asarray(model.resid), mode="markers",
        marker={"size": 6, "opacity": .48, "color": COLORS["green"]}, name="Residuos",
        hovertemplate="Ajustado: £%{x:,.0f}<br>Residuo: £%{y:,.0f}<extra></extra>"
    ))
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["gold"], line_width=2)
    fig.update_layout(title="Residuos frente a valores ajustados · M2", xaxis_title="Precio ajustado (£)", yaxis_title="Residuo (£)")
    return chart_layout(fig, 360)


def make_residual_histogram():
    resid = np.asarray(engine.models["M2"].resid)
    mu, sigma = float(resid.mean()), float(resid.std(ddof=1))
    x = np.linspace(resid.min(), resid.max(), 250)
    # Curva normal reescalada a la frecuencia del histograma.
    from scipy.stats import norm
    bin_width = (resid.max() - resid.min()) / 35
    y = norm.pdf(x, mu, sigma) * len(resid) * bin_width
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=resid, nbinsx=35, name="Residuos M2", marker_color=COLORS["blue"], opacity=.72))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Normal de referencia", line={"color": COLORS["gold"], "width": 3}))
    fig.update_layout(title="Distribución de residuos · M2", xaxis_title="Residuo (£)", yaxis_title="Frecuencia", barmode="overlay")
    return chart_layout(fig, 360)


def make_actual_predicted():
    from sklearn.model_selection import train_test_split
    import statsmodels.api as sm
    train, test = train_test_split(engine.data, test_size=.20, random_state=42)
    fitted = sm.OLS(train.price, sm.add_constant(train[["area_in_sq_ft", "no_of_bedrooms"]], has_constant="add")).fit()
    predicted = np.asarray(fitted.predict(sm.add_constant(test[["area_in_sq_ft", "no_of_bedrooms"]], has_constant="add")))
    actual = np.asarray(test.price)
    lo = float(min(actual.min(), predicted.min())); hi = float(max(actual.max(), predicted.max()))
    fig = go.Figure(go.Scatter(x=actual, y=predicted, mode="markers", name="Holdout M2",
        marker={"size": 6, "opacity": .48, "color": COLORS["green"]},
        hovertemplate="Real: £%{x:,.0f}<br>Estimado: £%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Referencia 45°", line={"color": COLORS["gold"], "dash": "dash", "width": 2}))
    fig.update_layout(title="Precios reales frente a estimados · M2", xaxis_title="Precio real (£)", yaxis_title="Precio estimado (£)")
    return chart_layout(fig, 370)


def make_error_comparison():
    vals = []
    labels = []
    for name in ("M1", "M2"):
        v = VALIDATION["models"][name]
        labels.append(name); vals.append((v["MAE_GBP"], v["RMSE_GBP"]))
    for label, key in [("M3 · Duan", "duan_smearing"), ("M3 · Lognormal", "lognormal_correction")]:
        v = VALIDATION["models"]["M3"][key]
        labels.append(label); vals.append((v["MAE_GBP"], v["RMSE_GBP"]))
    fig = go.Figure()
    fig.add_trace(go.Bar(name="MAE", x=labels, y=[v[0] for v in vals], marker_color=COLORS["blue"], hovertemplate="%{x}<br>MAE: £%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Bar(name="RMSE", x=labels, y=[v[1] for v in vals], marker_color=COLORS["gold"], hovertemplate="%{x}<br>RMSE: £%{y:,.0f}<extra></extra>"))
    fig.update_layout(title="Errores de predicción en holdout 80/20", xaxis_title="Especificación", yaxis_title="Error (£)", barmode="group")
    return chart_layout(fig, 370)


def chart_panel(title, graph_id, figure, subtitle=None):
    # La altura se fija tanto en la figura Plotly como en el componente Dash.
    # Esto evita que el gráfico se comprima dentro de su tarjeta.
    figure.update_layout(height=460, autosize=True)
    children = [html.H3(title, className="panel-title")]
    if subtitle:
        children.append(html.P(subtitle, className="small-copy"))
    children.append(dcc.Graph(
        id=graph_id,
        figure=figure,
        config={"displayModeBar": False, "responsive": True},
        style={"height": "460px", "width": "100%", "minHeight": "460px"}
    ))
    return html.Div(children, className="panel chart-panel")


app = Dash(__name__, title="London Hedonic Intelligence", suppress_callback_exceptions=True)
app.layout = html.Div([
    html.Aside([
        html.Div([html.Div("LHI", className="brand-mark"),
                  html.Div([html.Div("LONDON HEDONIC", className="brand-title"),
                            html.Div("INTELLIGENCE", className="brand-subtitle")])], className="brand"),
        html.Div("PLATAFORMA ACADÉMICA", className="side-label"),
        html.Nav([
            html.A([html.Span("⌂"), "Inicio"], href="#inicio", className="nav-item active"),
            html.A([html.Span("▥"), "Inferencia econométrica"], href="#inferencia", className="nav-item"),
            html.A([html.Span("⌁"), "Diagnósticos"], href="#diagnosticos", className="nav-item"),
            html.A([html.Span("◈"), "Simulador predictivo"], href="#simulador", className="nav-item"),
            html.A([html.Span("▤"), "Datos y metodología"], href="#metodologia", className="nav-item"),
        ], className="nav-list"),
        html.Div([html.Div("PROYECTO", className="side-label"),
                  html.P("Modelo hedónico de precios inmobiliarios de Londres"),
                  html.Small("Dataset integrado · Reestimación al iniciar")], className="side-bottom")
    ], className="sidebar"),
    html.Main([
        html.Section(id="inicio", children=[
            html.Div([html.Div("LONDON · ECONOMETRIC RESEARCH", className="eyebrow"),
                      html.H1("Comprender el valor de la vivienda en Londres", className="hero-title"),
                      html.P("Una lectura econométrica del mercado inmobiliario mediante modelos hedónicos, inferencia robusta y simulación predictiva.",
                             className="hero-copy"),
                      html.Div([html.Span("●"), " MOTOR ECONOMÉTRICO ACTIVO"], className="status-pill")],
                     className="hero"),
            html.Div([
                metric("OBSERVACIONES FINALES", f'{SUMMARY["sample"]["final_rows"]:,}', "Después de depuración y corte p99"),
                metric("PRECIO MEDIO", money(SUMMARY["descriptive_means"]["price_GBP"]), "Libras esterlinas"),
                metric("ÁREA MEDIA", f'{SUMMARY["descriptive_means"]["area_sq_ft"]:,.0f} sq ft', "Superficie construida"),
                metric("R² MODELO M3", f'{SUMMARY["models"]["M3"]["r_squared"]:.4f}', "Modelo doble logarítmico")
            ], className="metrics-grid"),
            html.Div(className="two-col chart-pair", children=[
                chart_panel("Relación entre precio y área", "chart-area-price", make_scatter_area_price()),
                chart_panel("Correlaciones entre variables", "chart-correlation", make_correlation_heatmap())
            ]),
            html.Div(className="panel", children=[
                section_header("RESUMEN EJECUTIVO", "Tres especificaciones, una misma vivienda",
                               "Los modelos se estiman al iniciar la aplicación utilizando London.csv."),
                make_table(model_comparison_rows())
            ]),
            html.Div(className="two-col", children=[
                html.Div(className="panel", children=[
                    html.H3("Qué explica el precio", className="panel-title"),
                    html.P("El área presenta una asociación positiva con el precio. En M3, el coeficiente de log(Área) se interpreta como elasticidad. El signo de dormitorios debe interpretarse condicionado al área y a la estructura de datos.")
                ]),
                html.Div(className="panel", children=[
                    html.H3("Lectura responsable", className="panel-title"),
                    html.P("Los resultados son asociaciones estimadas en una muestra observacional. No representan efectos causales ni garantizan el precio de una propiedad concreta.")
                ])
            ])
        ]),
        html.Section(id="inferencia", className="content-section", children=[
            section_header("01 · ESTIMACIÓN", "Inferencia econométrica",
                           "Coeficientes OLS y errores estándar robustos a heterocedasticidad HC1."),
            html.Div(className="panel", children=[html.H3("Comparación de modelos", className="panel-title"),
                                                   make_table(model_comparison_rows())]),
            html.Div(className="panel", children=[html.H3("Coeficientes y significancia robusta", className="panel-title"),
                                                   make_table(coefficient_rows())]),
            html.Div(className="panel", children=[
                chart_panel("Comparación de errores predictivos", "chart-error-comparison", make_error_comparison(),
                            "MAE y RMSE se expresan en libras y se calculan sobre el mismo conjunto de prueba.")
            ]),
            html.Div(className="note", children=[
                html.Strong("Interpretación de M3. "),
                "Al ser doble logarítmico, los coeficientes de log(Área) y log(Dormitorios) son elasticidades. ",
                "En M2, la inferencia HC1 puede cambiar la significancia respecto de los errores clásicos."
            ])
        ]),
        html.Section(id="diagnosticos", className="content-section", children=[
            section_header("02 · VALIDACIÓN DE SUPUESTOS", "Diagnósticos econométricos",
                           "Pruebas calculadas sobre los residuos de cada modelo."),
            html.Div(className="panel", children=[make_table(diagnostic_rows())]),
            html.Div(className="two-col chart-pair", children=[
                chart_panel("Residuos y valores ajustados", "chart-residual-fitted", make_residual_fitted()),
                chart_panel("Histograma de residuos", "chart-residual-hist", make_residual_histogram(),
                            "La curva normal es una referencia visual, no una prueba de normalidad.")
            ]),
            html.Div(className="two-col", children=[
                html.Div(className="panel", children=[
                    html.H3("Jarque-Bera", className="panel-title"),
                    html.P("Contrasta la normalidad de los residuos mediante asimetría y curtosis. Un p-valor pequeño aporta evidencia contra la normalidad.")
                ]),
                html.Div(className="panel", children=[
                    html.H3("Breusch-Pagan y HC1", className="panel-title"),
                    html.P("Breusch-Pagan evalúa heterocedasticidad. HC1 ajusta los errores estándar para una inferencia más robusta, pero no elimina la heterocedasticidad.")
                ])
            ]),
            html.Div(className="note", children=[
                "Durbin-Watson se incluye como estadístico descriptivo; al ser datos transversales, el orden de las filas no tiene necesariamente significado temporal. "
                "Los VIF se calculan para los predictores no constantes."
            ])
        ]),
        html.Section(id="simulador", className="content-section", children=[
            section_header("03 · APLICACIÓN", "Simulador predictivo",
                           "Introduce las características una sola vez y compara las tres especificaciones."),
            html.Div(className="sim-layout", children=[
                html.Div(className="panel", children=[
                    html.H3("Características de la propiedad", className="panel-title"),
                    html.Label("Área (pies cuadrados)", className="field-label"),
                    dcc.Input(id="area-input", type="number", min=1, max=100000, step=50, value=1500, className="field-input"),
                    html.Label("Número de dormitorios", className="field-label"),
                    dcc.Input(id="bedrooms-input", type="number", min=1, max=20, step=1, value=3, className="field-input"),
                    html.Button("Calcular estimaciones", id="predict-button", n_clicks=0, className="primary-button"),
                    html.Div("Los resultados son estimaciones estadísticas, no tasaciones profesionales.", className="input-hint")
                ]),
                html.Div(id="prediction-output", className="panel prediction-panel", children=[
                    html.Div("Introduce los datos y pulsa «Calcular estimaciones».", className="empty-state")
                ])
            ]),
            html.Div(className="panel", children=[
                html.H3("Validación fuera de muestra · holdout 80/20", className="panel-title"),
                html.P("Separación aleatoria reproducible (random_state = 42). M3 se evalúa en libras tras retransformación.",
                       className="small-copy"),
                make_table(validation_rows()),
                chart_panel("Desempeño sobre observaciones no usadas para entrenar", "chart-actual-predicted", make_actual_predicted(),
                            "Cada punto representa una vivienda del conjunto de prueba; la diagonal indica predicción perfecta.")
            ]),
            html.Div(className="note", children=[
                "Los intervalos de confianza de la media usan la matriz de covarianza HC1. "
                "Los intervalos de predicción se muestran como aproximaciones basadas en la varianza residual clásica; "
                "la heterocedasticidad detectada limita su interpretación. Para M3, los intervalos se calculan en logaritmos y se retransforman."
            ])
        ]),
        html.Section(id="metodologia", className="content-section", children=[
            section_header("04 · TRANSPARENCIA", "Datos y metodología",
                           "Origen, depuración, variables y decisiones de especificación."),
            html.Div(className="panel", children=[
                html.H3("Flujo de preparación", className="panel-title"),
                html.Ol([
                    html.Li(f'Archivo original: {SUMMARY["sample"]["raw_rows"]:,} registros.'),
                    html.Li(f'Después de valores positivos: {SUMMARY["sample"]["after_positive_filter"]:,} registros.'),
                    html.Li(f'Después del percentil 99: {SUMMARY["sample"]["final_rows"]:,} registros.'),
                    html.Li("Se conservan Price, Area y Bedrooms para los modelos."),
                    html.Li("Bathrooms y Receptions se excluyen porque son duplicados exactos de Bedrooms en la muestra depurada.")
                ], className="method-list")
            ]),
            html.Div(className="panel", children=[
                html.H3("Especificaciones", className="panel-title"),
                html.Div([html.Strong("M1 · "), "Price = β₀ + β₁ Area"]),
                html.Div([html.Strong("M2 · "), "Price = β₀ + β₁ Area + β₂ Bedrooms"]),
                html.Div([html.Strong("M3 · "), "log(Price) = β₀ + β₁ log(Area) + β₂ log(Bedrooms)"]),
                html.P("La aplicación reestima los modelos cada vez que se inicia el backend. El dataset está incluido dentro de la carpeta del proyecto.")
            ]),
            html.Div(className="note", children=[
                "Nota metodológica: el umbral p99 se replica antes de la separación train/test para mantener consistencia con el notebook. "
                "Para una evaluación predictiva definitiva convendría estimar el umbral usando únicamente el conjunto de entrenamiento."
            ])
        ]),
        html.Footer("LONDON HEDONIC INTELLIGENCE · PROYECTO ACADÉMICO · 2026", className="footer")
    ], className="main-content")
], className="app-shell")

@app.callback(
    Output("prediction-output", "children"),
    Input("predict-button", "n_clicks"),
    State("area-input", "value"),
    State("bedrooms-input", "value"),
    prevent_initial_call=True
)
def update_prediction(n_clicks, area, bedrooms):
    if area is None or bedrooms is None or area <= 0 or bedrooms <= 0:
        return html.Div("Introduce valores positivos para área y dormitorios.", className="error-state")
    try:
        result = engine.predict(float(area), int(bedrooms))
    except Exception as exc:
        return html.Div(f"No se pudo calcular: {exc}", className="error-state")

    def prediction_card(title, estimate, ci, pi, subtitle):
        return html.Div([
            html.Div(title, className="prediction-name"),
            html.Div(money(estimate), className="prediction-value"),
            html.Div(subtitle, className="prediction-subtitle"),
            html.Div("IC 95 % de la media", className="interval-label"),
            html.Div(f"{money(ci[0])} — {money(ci[1])}", className="interval-value"),
            html.Div("IP 95 % individual (aprox.)", className="interval-label"),
            html.Div(f"{money(pi[0])} — {money(pi[1])}", className="interval-value")
        ], className="prediction-card")

    m1 = result["M1_GBP"]
    m2 = result["M2_GBP"]
    m3d = result["M3"]["duan_smearing"]
    m3l = result["M3"]["lognormal_correction"]
    cards = [
        prediction_card("M1 · Lineal simple", m1["mean"],
                        [m1["mean_ci_lower"], m1["mean_ci_upper"]],
                        [m1["prediction_lower_nonnegative_display"], max(0, m1["prediction_upper"])],
                        "Estimación en escala de precios"),
        prediction_card("M2 · Lineal múltiple", m2["mean"],
                        [m2["mean_ci_lower"], m2["mean_ci_upper"]],
                        [m2["prediction_lower_nonnegative_display"], max(0, m2["prediction_upper"])],
                        "Área y dormitorios"),
        prediction_card("M3 · Duan Smearing", m3d["point_estimate_GBP"],
                        m3d["mean_ci_GBP"], m3d["prediction_interval_GBP_log_transformed"],
                        f'Factor de retransformación: {m3d["factor"]:.5f}'),
        prediction_card("M3 · Corrección lognormal", m3l["point_estimate_GBP"],
                        m3l["mean_ci_GBP"], m3l["prediction_interval_GBP_log_transformed"],
                        f'Factor de retransformación: {m3l["factor"]:.5f}')
    ]
    return html.Div([
        html.Div(f"Resultados para {float(area):,.0f} sq ft · {int(bedrooms)} dormitorios", className="result-heading"),
        html.Div(cards, className="prediction-grid")
    ])

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
