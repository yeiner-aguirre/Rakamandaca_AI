"""
============================================================================
 RAKAMANDACA AI - Backend API (FastAPI)
 Samsung Innovation Campus 2026 - Capstone Project
============================================================================
 Endpoints:
   POST /predict-price    -> Prediccion del precio cotizado (Modelo 1)
   POST /predict-overrun  -> Prediccion de riesgo de sobrecosto (Modelo 2)
============================================================================
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
import joblib
import pandas as pd
import os

app = FastAPI(
    title="Rakamandaca AI API",
    description="Cotizador Inteligente con Deep Learning - Samsung Innovation Campus 2026",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Variables globales
modelo_precio = None
modelo_sobrecosto = None
preprocessor = None
target_scaler = None
scaler_m2 = None


# =========================================================================
# Esquemas de datos (Pydantic)
# =========================================================================
class CotizacionRequest(BaseModel):
    tipo_estudio: str
    metodologia_tecnica: str
    alcance: str
    nivel_dificultad: str
    pais: str
    cliente: str
    anio: int
    n_paises: int
    multipais: int
    horas_presupuestadas: int
    personas_presupuestadas: int
    duracion_plan_semanas: int
    pct_aporte_fijos_presupuestado: float
    pct_impuesto: float
    pct_ganancia_objetivo: float


class SeguimientoRequest(BaseModel):
    pct_avance_plan: float
    pct_avance_real: float
    horas_plan_acumuladas: float
    horas_real_acumuladas: float
    costo_plan_acumulado_cop: float
    costo_real_acumulado_cop: float
    presupuesto_consumido_pct: float
    indice_desempeno_costos_cpi: float
    desviacion_proyectada_pct: float


# =========================================================================
# Carga de modelos al iniciar el servidor
# =========================================================================
@app.on_event("startup")
def load_models():
    global modelo_precio, modelo_sobrecosto, preprocessor, target_scaler, scaler_m2
    try:
        modelo_precio = tf.keras.models.load_model("modelo_precio.keras")
        preprocessor = joblib.load(os.path.join("..", "notebooks", "processed_data", "preprocessor.joblib"))
        target_scaler = joblib.load(os.path.join("..", "notebooks", "processed_data", "target_scaler.joblib"))
        print("[OK] Modelo 1 (Precio) cargado exitosamente.")
    except Exception as e:
        print(f"[ERROR] Modelo 1: {e}")

    try:
        modelo_sobrecosto = tf.keras.models.load_model("modelo_sobrecosto.keras")
        scaler_m2 = joblib.load(os.path.join("..", "notebooks", "processed_data_m2", "scaler.joblib"))
        print("[OK] Modelo 2 (Sobrecostos) cargado exitosamente.")
    except Exception as e:
        print(f"[ERROR] Modelo 2: {e}")


# =========================================================================
# Endpoints
# =========================================================================
@app.get("/")
def home():
    return {
        "app": "Rakamandaca AI",
        "version": "2.0.0",
        "modelos": {
            "precio": modelo_precio is not None,
            "sobrecosto": modelo_sobrecosto is not None
        }
    }


@app.post("/predict-price")
def predict_price(req: CotizacionRequest):
    if modelo_precio is None or preprocessor is None:
        raise HTTPException(status_code=500, detail="Modelo de precio no disponible.")

    try:
        # Construir DataFrame con las mismas columnas del entrenamiento
        data = pd.DataFrame([{
            'tipo_estudio': req.tipo_estudio,
            'metodologia_tecnica': req.metodologia_tecnica,
            'alcance': req.alcance,
            'nivel_dificultad': req.nivel_dificultad,
            'pais': req.pais,
            'cliente': req.cliente,
            'anio': req.anio,
            'n_paises': req.n_paises,
            'multipais': req.multipais,
            'horas_presupuestadas': req.horas_presupuestadas,
            'personas_presupuestadas': req.personas_presupuestadas,
            'duracion_plan_semanas': req.duracion_plan_semanas,
            'pct_aporte_fijos_presupuestado': req.pct_aporte_fijos_presupuestado,
            'pct_impuesto': req.pct_impuesto,
            'pct_ganancia_objetivo': req.pct_ganancia_objetivo,
        }])

        # Preprocesar
        X = preprocessor.transform(data)

        # Predecir (escala transformada)
        pred_scaled = modelo_precio.predict(X).ravel()

        # Invertir transformaciones: StandardScaler -> expm1(log1p)
        pred_log = target_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
        precio_cop = float(np.expm1(pred_log[0]))

        return {
            "status": "success",
            "precio_sugerido_cop": round(max(precio_cop, 0), 0),
            "moneda": "COP",
            "inputs": req.dict()
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict-overrun")
def predict_overrun(req: SeguimientoRequest):
    if modelo_sobrecosto is None or scaler_m2 is None:
        raise HTTPException(status_code=500, detail="Modelo de sobrecostos no disponible.")

    try:
        features = np.array([[
            req.pct_avance_plan,
            req.pct_avance_real,
            req.horas_plan_acumuladas,
            req.horas_real_acumuladas,
            req.costo_plan_acumulado_cop,
            req.costo_real_acumulado_cop,
            req.presupuesto_consumido_pct,
            req.indice_desempeno_costos_cpi,
            req.desviacion_proyectada_pct,
        ]])

        X = scaler_m2.transform(features)
        probabilidad = float(modelo_sobrecosto.predict(X)[0][0])

        return {
            "status": "success",
            "probabilidad_sobrecosto": round(probabilidad, 4),
            "riesgo": "Alto" if probabilidad > 0.7 else ("Medio" if probabilidad > 0.4 else "Bajo"),
            "inputs": req.dict()
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
