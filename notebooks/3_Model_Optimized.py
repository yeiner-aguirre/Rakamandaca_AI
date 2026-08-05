"""
============================================================================
 RAKAMANDACA AI - Fase B v2: Modelo de Precio OPTIMIZADO
 Samsung Innovation Campus 2026 - Capstone Project
============================================================================
 Optimizaciones aplicadas:
   - Arquitectura mas amplia (512 -> 256 -> 128 -> 64 -> 32)
   - Learning Rate inicial mas bajo (0.0005)
   - Batch size mas pequeno (32) para mejor generalizacion
   - Mas epocas (300) con EarlyStopping patience 30
   - Regularizacion L2 en capas densas
============================================================================
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os
import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

print("=" * 70)
print(" MODELO 1 OPTIMIZADO: Prediccion del Precio Cotizado")
print("=" * 70)

# 1. Cargar datos
X_train = np.load("processed_data/X_train.npy")
X_test = np.load("processed_data/X_test.npy")
y_train = np.load("processed_data/y_train.npy")
y_test = np.load("processed_data/y_test.npy")
y_test_original = np.load("processed_data/y_test_original.npy")
target_scaler = joblib.load("processed_data/target_scaler.joblib")

input_dim = X_train.shape[1]
print(f"\n[OK] Features: {input_dim} | Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# 2. Arquitectura Optimizada con Regularizacion L2
REG = l2(1e-4)

model = Sequential([
    Input(shape=(input_dim,)),

    Dense(512, activation='relu', kernel_regularizer=REG),
    BatchNormalization(),
    Dropout(0.4),

    Dense(256, activation='relu', kernel_regularizer=REG),
    BatchNormalization(),
    Dropout(0.35),

    Dense(128, activation='relu', kernel_regularizer=REG),
    BatchNormalization(),
    Dropout(0.3),

    Dense(64, activation='relu', kernel_regularizer=REG),
    BatchNormalization(),
    Dropout(0.2),

    Dense(32, activation='relu'),

    Dense(1, activation='linear')
])

# 3. Compilacion con LR bajo para convergencia estable
model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss='huber',
    metrics=['mae']
)

print("\n[INFO] Resumen del Modelo Optimizado:")
model.summary()

# 4. Callbacks agresivos
api_dir = os.path.join("..", "api")
os.makedirs(api_dir, exist_ok=True)
model_path = os.path.join(api_dir, "modelo_precio.keras")

callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=30,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        filepath=model_path,
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=1e-7,
        verbose=1
    )
]

# 5. Entrenamiento extendido
print("\n[INFO] Iniciando entrenamiento optimizado (hasta 300 epocas)...\n")

history = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=300,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# 6. Evaluacion Completa
print("\n" + "=" * 70)
print(" EVALUACION FINAL DEL MODELO OPTIMIZADO")
print("=" * 70)

y_pred_scaled = model.predict(X_test).ravel()
y_pred_log = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
y_pred_cop = np.expm1(y_pred_log)

# Metricas
mae_cop = mean_absolute_error(y_test_original, y_pred_cop)
r2 = r2_score(y_test_original, y_pred_cop)
mask = y_test_original > 0
mape = np.mean(np.abs((y_test_original[mask] - y_pred_cop[mask]) / y_test_original[mask])) * 100

# Mediana del error porcentual (mas robusta que MAPE)
median_pe = np.median(np.abs((y_test_original[mask] - y_pred_cop[mask]) / y_test_original[mask])) * 100

print(f"\n  R2 Score:                      {r2:.4f}")
print(f"  MAE (Error Absoluto Medio):    ${mae_cop:,.0f} COP")
print(f"  MAPE (Error Porcentual Medio): {mape:.2f}%")
print(f"  Mediana Error Porcentual:      {median_pe:.2f}%")
print(f"  Precio Promedio Real:          ${y_test_original.mean():,.0f} COP")
print(f"  Ratio MAE/Precio Promedio:     {mae_cop/y_test_original.mean()*100:.2f}%")

# Ejemplos
print(f"\n  {'Real (COP)':>20} | {'Prediccion (COP)':>20} | {'Error %':>10}")
print(f"  {'-'*20} | {'-'*20} | {'-'*10}")
for i in range(min(15, len(y_test_original))):
    real = y_test_original[i]
    pred = y_pred_cop[i]
    err = abs(real - pred) / real * 100 if real > 0 else 0
    print(f"  ${real:>19,.0f} | ${pred:>19,.0f} | {err:>8.1f}%")

print(f"\n[OK] Modelo optimizado guardado en: {model_path}")

# Guardar historial
np.save("processed_data/history_loss.npy", history.history['loss'])
np.save("processed_data/history_val_loss.npy", history.history['val_loss'])

print("\n[OK] Entrenamiento optimizado completado.")
