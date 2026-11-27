# Priorización de llamadas para la venta de depósitos a término

Proyecto Integrador de Ciencia de Datos · Maestría en Inteligencia Artificial · Universidad de La Salle
**Autor:** Daniel Esteban Suárez Poveda · **Docente:** Fabian Camilo Castro Riveros · Noviembre de 2026

| Recurso | Enlace |
|---|---|
| Dashboard en vivo | https://[ACTUALIZAR].streamlit.app |
| Video de la sustentación (YouTube) | https://youtu.be/[ACTUALIZAR] |
| Informe técnico final | [`reports/Informe_Final_Proyecto_Integrador_Daniel_Suarez.docx`](reports/) |

## Problema

Un banco portugués vende depósitos a término por teléfono y solo el 11,3 % de las llamadas termina en venta.
Con el conjunto de datos *Bank Marketing* (41 188 contactos, mayo 2008 – noviembre 2010) el proyecto resuelve tres preguntas:

| Bloque | Pregunta | Modelo final | Resultado en prueba |
|---|---|---|---|
| Clasificación | ¿Qué clientes suscribirán, sabiéndolo antes de llamar? | XGBoost | PR-AUC 0,479 · ROC-AUC 0,812 · lift 4,6 en el primer decil |
| Regresión | ¿Cuánto durará la llamada? | XGBoost Regressor | R² 0,124 (log) · error de 4,6 % en el tiempo total de 200 llamadas |
| Clustering | ¿Qué segmentos de clientes existen? | K-Means (K = 3) | Silueta 0,365 · tasas de suscripción de 5 %, 16 % y 48 % |

## Estructura

```
├── data/
│   ├── raw/bank-additional-full.csv        # datos originales de UCI (CC BY 4.0)
│   └── processed/bank_dashboard.csv.gz     # datos con predicciones, segmentos y PCA para el dashboard
├── notebooks/
│   ├── Lab_Visualizacion_Banca_Daniel_Suarez.ipynb          # Fase 1: problema y EDA
│   ├── Fase2_Preparacion_Modelo_Base_Daniel_Suarez.ipynb    # Fase 2: preparación y modelos base
│   ├── Fase3_Modelado_Avanzado_Evaluacion_Daniel_Suarez.ipynb  # Fase 3: modelado, MLP, clustering, SHAP
│   └── Fase4_Dashboard_Despliegue_Daniel_Suarez.ipynb       # Fase 4: modelos finales, artefactos y dashboard
├── src/preparacion.py                      # preparación compartida por notebooks y dashboard
├── dashboard/
│   ├── app.py                              # aplicación Streamlit
│   ├── requirements.txt                    # dependencias del despliegue
│   └── modelos/                            # modelos entrenados (.joblib) y metricas.json
├── reports/                                # informe técnico final y capturas del dashboard
├── requirements.txt                        # versiones exactas de todo el proyecto
└── .streamlit/config.toml                  # tema del dashboard
```

## Ejecución

```bash
python -m venv .venv && source .venv/bin/activate      # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run dashboard/app.py                          # abre http://localhost:8501
```

Para regenerar los modelos y los datos del dashboard, ejecutar `notebooks/Fase4_Dashboard_Despliegue_Daniel_Suarez.ipynb`
de principio a fin (unos 2 minutos). Los notebooks de las Fases 1 a 3 descargan los datos de UCI por sí solos y usan la semilla 42.

## Despliegue (Streamlit Community Cloud)

1. Entrar a https://share.streamlit.io con la cuenta de GitHub.
2. **Create app ▸ Deploy a public app from GitHub** · repositorio: este · rama: `main` · archivo principal: `dashboard/app.py`.
3. En **Advanced settings**, elegir la versión de Python indicada en la primera línea de `requirements.txt`.

## Módulos del dashboard

1. **Filtros dinámicos:** periodo de la campaña, conjunto de datos, segmento, canal, resultado previo, ocupación, edad, Euribor y contactos.
2. **Tarjetas KPI:** indicadores de la selección (contactos, tasa, suscripciones captadas con el 20 % mejor puntuado, duración) y del modelo en prueba.
3. **Predicción en vivo:** formulario de un cliente → probabilidad, decisión según el umbral, duración esperada, segmento y explicación SHAP.
4. **Segmentación:** mapa PCA 2D/3D interactivo de los segmentos y su perfil numérico promedio.

## Datos y licencia

Moro, S., Rita, P. y Cortez, P. (2014). *Bank Marketing* [Conjunto de datos]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5K306 · Licencia CC BY 4.0.
