"""
============================================================================
 RAKAMANDACA AI - Fase A: Preprocesamiento Experto de Datos
 Samsung Innovation Campus 2026 - Capstone Project
============================================================================
 Este script prepara las 3 hojas del Excel para el entrenamiento de los
 modelos de Deep Learning, siguiendo estrictamente las indicaciones del
 Diccionario de variables proporcionado por Rakamandaca.
============================================================================
"""

import pandas as pd
import numpy as np
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass


# =========================================================================
# 1. CARGA DE DATOS - Las 3 hojas del Excel
# =========================================================================
print("=" * 70)
print(" RAKAMANDACA AI - Preprocesamiento Experto de Datos")
print("=" * 70)

data_path = os.path.join("..", "data", "cotizaciones_rakamandaka_ajustada_para_modelos_v2.xlsx")
xl = pd.ExcelFile(data_path)

df_proyectos = xl.parse("Proyectos")
df_seguimiento = xl.parse("Seguimiento_ejecucion")
df_diccionario = xl.parse("Diccionario")

print(f"\n[OK] Hoja 'Proyectos':             {df_proyectos.shape[0]} registros x {df_proyectos.shape[1]} columnas")
print(f"[OK] Hoja 'Seguimiento_ejecucion': {df_seguimiento.shape[0]} registros x {df_seguimiento.shape[1]} columnas")
print(f"[OK] Hoja 'Diccionario':           {df_diccionario.shape[0]} variables documentadas")


# =========================================================================
# 2. MODELO 1 - PREDICCION DEL PRECIO COTIZADO (Regresion)
#    Target: precio_cotizado_cop
#    Features: Todas las marcadas como "Predictor disponible en cotizacion"
#    segun el Diccionario de variables.
# =========================================================================
print("\n" + "=" * 70)
print(" MODELO 1: Prediccion del Precio Cotizado")
print("=" * 70)

# Variables de entrada segun el Diccionario (momento_disponibilidad = Cotizacion)
features_modelo1 = [
    # Categoricas
    'tipo_estudio',                    # Tipo de servicio Rakamandaca (10 categorias)
    'metodologia_tecnica',             # Metodologia de investigacion (8 categorias)
    'alcance',                         # Basico / Estandar / Complejo
    'nivel_dificultad',                # Baja / Media / Alta / Muy alta
    'pais',                            # Geografia del cliente (9 valores)
    'cliente',                         # Cliente recurrente (34 valores, opcional pero valioso)
    # Numericas
    'anio',                            # Ano de la cotizacion
    'n_paises',                        # Numero de paises involucrados
    'multipais',                       # Indicador binario multipais
    'horas_presupuestadas',            # Esfuerzo en horas planificadas
    'personas_presupuestadas',         # Tamano del equipo
    'duracion_plan_semanas',           # Duracion planificada
    'pct_aporte_fijos_presupuestado',  # % aporte a costos fijos
    'pct_impuesto',                    # % impuesto aplicado
    'pct_ganancia_objetivo',           # Margen objetivo (variable clave del reto)
]

target_col = 'precio_cotizado_cop'

print(f"\n[INFO] Variables de entrada seleccionadas: {len(features_modelo1)}")
print(f"[INFO] Variable objetivo: {target_col}")

# Extraer features y target
X = df_proyectos[features_modelo1].copy()
y = df_proyectos[target_col].copy()

# Verificar datos nulos
nulos = X.isnull().sum().sum() + y.isnull().sum()
print(f"[INFO] Valores nulos encontrados: {nulos}")

# Identificar columnas por tipo
cat_cols = ['tipo_estudio', 'metodologia_tecnica', 'alcance',
            'nivel_dificultad', 'pais', 'cliente']
num_cols = [c for c in features_modelo1 if c not in cat_cols]

print(f"\n[INFO] Variables categoricas ({len(cat_cols)}): {cat_cols}")
print(f"[INFO] Variables numericas ({len(num_cols)}): {num_cols}")

# Mostrar valores unicos de cada categorica
print("\n[INFO] Categorias reales del dataset:")
for col in cat_cols:
    valores = X[col].unique()
    if len(valores) <= 15:
        print(f"  {col}: {sorted(valores.tolist())}")
    else:
        print(f"  {col}: {len(valores)} valores unicos")

# Estadisticas del target
print(f"\n[INFO] Estadisticas del precio cotizado (COP):")
print(f"  Min:    ${y.min():>15,.0f}")
print(f"  Media:  ${y.mean():>15,.0f}")
print(f"  Mediana:${y.median():>15,.0f}")
print(f"  Max:    ${y.max():>15,.0f}")
print(f"  Std:    ${y.std():>15,.0f}")

# =========================================================================
# 3. TRANSFORMACION LOGARITMICA DEL TARGET
#    Los precios van de $800K a $461M COP. Esta distribucion tan sesgada
#    impide que la red neuronal aprenda correctamente. Aplicamos log1p
#    para comprimir el rango y luego invertimos con expm1 en la prediccion.
# =========================================================================
print("\n[INFO] Aplicando transformacion logaritmica al target (log1p)...")
y_log = np.log1p(y)
print(f"  Rango original:     [{y.min():,.0f} - {y.max():,.0f}]")
print(f"  Rango transformado: [{y_log.min():.4f} - {y_log.max():.4f}]")

# Guardar el scaler del target para inversion posterior
target_scaler = StandardScaler()
y_log_scaled = target_scaler.fit_transform(y_log.values.reshape(-1, 1)).ravel()

# =========================================================================
# 4. PIPELINE DE PREPROCESAMIENTO (Scikit-Learn)
# =========================================================================
print("\n[INFO] Construyendo pipeline de preprocesamiento...")

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])

X_processed = preprocessor.fit_transform(X)
print(f"[OK] Dimensiones finales de X: {X_processed.shape}")

# =========================================================================
# 5. DIVISION DE DATOS
# =========================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y_log_scaled, test_size=0.2, random_state=42
)

print(f"\n[OK] Division de datos:")
print(f"  Entrenamiento: {X_train.shape[0]} muestras")
print(f"  Prueba:        {X_test.shape[0]} muestras")

# =========================================================================
# 6. GUARDAR ARTEFACTOS
# =========================================================================
os.makedirs("processed_data", exist_ok=True)

np.save("processed_data/X_train.npy", X_train)
np.save("processed_data/X_test.npy", X_test)
np.save("processed_data/y_train.npy", y_train)
np.save("processed_data/y_test.npy", y_test)

# Guardar tambien y_test en escala original para evaluar metricas reales
y_test_original = df_proyectos[target_col].iloc[
    train_test_split(range(len(df_proyectos)), test_size=0.2, random_state=42)[1]
].values
np.save("processed_data/y_test_original.npy", y_test_original)

joblib.dump(preprocessor, "processed_data/preprocessor.joblib")
joblib.dump(target_scaler, "processed_data/target_scaler.joblib")
joblib.dump(features_modelo1, "processed_data/features_list.joblib")
joblib.dump(cat_cols, "processed_data/cat_cols.joblib")
joblib.dump(num_cols, "processed_data/num_cols.joblib")

print("\n[OK] Artefactos guardados en processed_data/")


# =========================================================================
# 7. MODELO 2 - PREDICCION DE SOBRECOSTOS (Clasificacion)
#    Usando la hoja Seguimiento_ejecucion (24,000 registros)
#    Target: target_sobrecosto_final (0 o 1)
# =========================================================================
print("\n" + "=" * 70)
print(" MODELO 2: Prediccion de Sobrecostos (Clasificacion)")
print("=" * 70)

# Features del seguimiento de ejecucion
features_modelo2 = [
    'pct_avance_plan',
    'pct_avance_real',
    'horas_plan_acumuladas',
    'horas_real_acumuladas',
    'costo_plan_acumulado_cop',
    'costo_real_acumulado_cop',
    'presupuesto_consumido_pct',
    'indice_desempeno_costos_cpi',
    'desviacion_proyectada_pct',
]

target_modelo2 = 'target_sobrecosto_final'

X2 = df_seguimiento[features_modelo2].copy()
y2 = df_seguimiento[target_modelo2].copy()

print(f"\n[INFO] Variables de entrada: {len(features_modelo2)}")
print(f"[INFO] Total de registros de seguimiento: {len(X2)}")
print(f"[INFO] Distribucion del target:")
print(f"  Sin sobrecosto (0): {(y2 == 0).sum()} ({(y2 == 0).mean()*100:.1f}%)")
print(f"  Con sobrecosto (1): {(y2 == 1).sum()} ({(y2 == 1).mean()*100:.1f}%)")

# Escalar features
scaler_m2 = StandardScaler()
X2_scaled = scaler_m2.fit_transform(X2)

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2_scaled, y2, test_size=0.2, random_state=42
)

print(f"\n[OK] Division de datos Modelo 2:")
print(f"  Entrenamiento: {X2_train.shape[0]} muestras")
print(f"  Prueba:        {X2_test.shape[0]} muestras")

# Guardar
os.makedirs("processed_data_m2", exist_ok=True)
np.save("processed_data_m2/X_train.npy", X2_train)
np.save("processed_data_m2/X_test.npy", X2_test)
np.save("processed_data_m2/y_train.npy", y2_train)
np.save("processed_data_m2/y_test.npy", y2_test)
joblib.dump(scaler_m2, "processed_data_m2/scaler.joblib")
joblib.dump(features_modelo2, "processed_data_m2/features_list.joblib")

print("[OK] Artefactos del Modelo 2 guardados en processed_data_m2/")

print("\n" + "=" * 70)
print(" PREPROCESAMIENTO COMPLETO - Ambos modelos listos para entrenar")
print("=" * 70)
