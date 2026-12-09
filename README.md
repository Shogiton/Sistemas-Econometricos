# London Hedonic Intelligence — versión unificada

Aplicación local Dash + motor econométrico + dataset `London.csv`.

## Requisitos
- Python 3.10 o superior
- Conexión a internet durante la primera instalación de dependencias

## Ejecutar en Windows
Abre CMD o PowerShell en esta carpeta y ejecuta:

```bash
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Después abre: http://127.0.0.1:8050

## Ejecutar en macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Abre: http://127.0.0.1:8050

## Contenido
- `app.py`: interfaz Dash y simulador interactivo.
- `econometric_engine.py`: estimación M1/M2/M3, diagnósticos, HC1, validación y predicción.
- `London.csv`: dataset integrado.
- `assets/styles.css`: diseño visual.

El backend reestima los modelos cada vez que se inicia la aplicación. No es necesario cargar el CSV manualmente.

## Consideraciones metodológicas
- Se replica la depuración del notebook: valores positivos y corte de precio p99.
- Bedrooms se conserva como predictor porque Bathrooms y Receptions son duplicados exactos en la muestra depurada.
- HC1 modifica la inferencia (errores estándar), no los coeficientes OLS.
- La validación usa holdout aleatorio 80/20 con `random_state=42`; el umbral p99 se calcula antes de la partición para replicar el notebook.
- Los intervalos de predicción son aproximados y deben leerse con cautela debido a la heterocedasticidad detectada.
- Los resultados son asociaciones estadísticas, no efectos causales ni tasaciones profesionales.

Si el puerto 8050 está ocupado, cierra la otra aplicación que lo utiliza o cambia `port=8050` al final de `app.py`.

## Gráficos interactivos incluidos
La aplicación incorpora seis visualizaciones Plotly conectadas al dataset y a los resultados recalculados al iniciar:
1. Dispersión de precio frente a superficie, con recta estimada M1.
2. Mapa de calor de correlaciones de Pearson.
3. Residuos frente a valores ajustados para M2.
4. Histograma de residuos de M2 con curva normal de referencia.
5. Precios reales frente a estimados en el conjunto holdout de M2.
6. Comparación de MAE y RMSE entre M1, M2 y las dos retrans formaciones de M3.

Los gráficos son interactivos: permiten pasar el cursor para consultar valores, ampliar zonas y activar/desactivar series desde la leyenda.
