"""
============================================================================
 RAKAMANDACA AI - Fase B: Entrenamiento de Modelos Deep Learning
 Samsung Innovation Campus 2026 - Capstone Project
============================================================================
 Este script entrena DOS modelos:
   Modelo 1: Red Neuronal Profunda (DNN) para predecir el precio cotizado
   Modelo 2: Red Neuronal para clasificar riesgo de sobrecosto
 Frameworks: TensorFlow y Keras
============================================================================
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os
import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass


# =========================================================================
# MODELO 1 - PREDICCION DEL PRECIO COTIZADO (Regresion)
# =========================================================================
print("=" * 70)
print(" MODELO 1: Entrenamiento - Prediccion del Precio Cotizado")
print("=" * 70)

# 1. Cargar datos procesados
X_train = np.load("processed_data/X_train.npy")
X_test = np.load("processed_data/X_test.npy")
y_train = np.load("processed_data/y_train.npy")
y_test = np.load("processed_data/y_test.npy")
y_test_original = np.load("processed_data/y_test_original.npy")
target_scaler = joblib.load("processed_data/target_scaler.joblib")

input_dim = X_train.shape[1]
print(f"\n[OK] Datos cargados: {X_train.shape[0]} train, {X_test.shape[0]} test")
print(f"[OK] Numero de features: {input_dim}")

# 2. Arquitectura de la Red Neuronal Profunda
print("\n[INFO] Construyendo arquitectura DNN...")

model = Sequential([
    Input(shape=(input_dim,)),

    # Bloque 1 - Capa amplia para capturar patrones generales
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    # Bloque 2 - Refinamiento de patrones
    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.25),

    # Bloque 3 - Extraccion de relaciones complejas
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),

    # Bloque 4 - Compresion final
    Dense(32, activation='relu'),

    # Salida - Regresion (1 neurona, activacion lineal)
    Dense(1, activation='linear')
])

# 3. Compilacion
optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='huber', metrics=['mae'])

print("\n[INFO] Resumen del Modelo 1:")
model.summary()

# 4. Callbacks
api_dir = os.path.join("..", "api")
os.makedirs(api_dir, exist_ok=True)
model_path = os.path.join(api_dir, "modelo_precio.keras")

callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=20,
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
        patience=7,
        min_lr=1e-6,
        verbose=1
    )
]

# 5. Entrenamiento
print("\n[INFO] Iniciando entrenamiento del Modelo 1...")
print("[INFO] Observa como el 'loss' y 'mae' descienden epoca tras epoca.\n")

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=200,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)

# 6. Evaluacion Completa
print("\n" + "-" * 70)
print(" EVALUACION DEL MODELO 1")
print("-" * 70)

# Predecir en escala transformada
y_pred_scaled = model.predict(X_test).ravel()

# Invertir la transformacion para obtener precios reales (COP)
y_pred_log = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
y_pred_cop = np.expm1(y_pred_log)  # Invertir log1p

# Metricas en escala real (COP)
mae_cop = mean_absolute_error(y_test_original, y_pred_cop)
r2 = r2_score(y_test_original, y_pred_cop)

# MAPE (Mean Absolute Percentage Error)
mask = y_test_original > 0
mape = np.mean(np.abs((y_test_original[mask] - y_pred_cop[mask]) / y_test_original[mask])) * 100

print(f"\n  R2 Score:                    {r2:.4f}")
print(f"  MAE (Error Absoluto Medio):  ${mae_cop:,.0f} COP")
print(f"  MAPE (Error Porcentual):     {mape:.2f}%")
print(f"  Precio Promedio Real:        ${y_test_original.mean():,.0f} COP")
print(f"  Ratio MAE/Precio Promedio:   {mae_cop/y_test_original.mean()*100:.2f}%")

# Mostrar ejemplos de predicciones
print(f"\n  Ejemplos de predicciones vs valores reales:")
print(f"  {'Real (COP)':>20} | {'Prediccion (COP)':>20} | {'Error %':>10}")
print(f"  {'-'*20} | {'-'*20} | {'-'*10}")
for i in range(min(10, len(y_test_original))):
    real = y_test_original[i]
    pred = y_pred_cop[i]
    err = abs(real - pred) / real * 100 if real > 0 else 0
    print(f"  ${real:>19,.0f} | ${pred:>19,.0f} | {err:>8.1f}%")

print(f"\n[OK] Modelo 1 guardado en: {model_path}")

# Guardar historial de entrenamiento para graficas
np.save("processed_data/history_loss.npy", history.history['loss'])
np.save("processed_data/history_val_loss.npy", history.history['val_loss'])
np.save("processed_data/history_mae.npy", history.history['mae'])
np.save("processed_data/history_val_mae.npy", history.history['val_mae'])


# =========================================================================
# MODELO 2 - PREDICCION DE SOBRECOSTOS (Clasificacion)
# =========================================================================
print("\n\n" + "=" * 70)
print(" MODELO 2: Entrenamiento - Prediccion de Sobrecostos")
print("=" * 70)

X2_train = np.load("processed_data_m2/X_train.npy")
X2_test = np.load("processed_data_m2/X_test.npy")
y2_train = np.load("processed_data_m2/y_train.npy")
y2_test = np.load("processed_data_m2/y_test.npy")

input_dim_2 = X2_train.shape[1]
print(f"\n[OK] Datos cargados: {X2_train.shape[0]} train, {X2_test.shape[0]} test")

# Arquitectura para Clasificacion Binaria
model2 = Sequential([
    Input(shape=(input_dim_2,)),

    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),

    Dense(32, activation='relu'),

    # Salida - Clasificacion binaria (sigmoid)
    Dense(1, activation='sigmoid')
])

model2.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\n[INFO] Resumen del Modelo 2:")
model2.summary()

model2_path = os.path.join(api_dir, "modelo_sobrecosto.keras")

callbacks_m2 = [
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
    ModelCheckpoint(filepath=model2_path, monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1)
]

print("\n[INFO] Iniciando entrenamiento del Modelo 2...\n")

history2 = model2.fit(
    X2_train, y2_train,
    validation_split=0.2,
    epochs=100,
    batch_size=128,
    callbacks=callbacks_m2,
    verbose=1
)

# Evaluacion del Modelo 2
print("\n" + "-" * 70)
print(" EVALUACION DEL MODELO 2")
print("-" * 70)

loss2, acc2 = model2.evaluate(X2_test, y2_test, verbose=0)
y2_pred = (model2.predict(X2_test) > 0.5).astype(int).ravel()

from sklearn.metrics import classification_report, confusion_matrix

print(f"\n  Accuracy:  {acc2*100:.2f}%")
print(f"  Loss:      {loss2:.4f}")
print(f"\n  Reporte de Clasificacion:")
print(classification_report(y2_test, y2_pred, target_names=['Sin sobrecosto', 'Con sobrecosto']))
print(f"  Matriz de Confusion:")
cm = confusion_matrix(y2_test, y2_pred)
print(f"    {cm}")

print(f"\n[OK] Modelo 2 guardado en: {model2_path}")

# Guardar historial modelo 2
np.save("processed_data_m2/history_loss.npy", history2.history['loss'])
np.save("processed_data_m2/history_val_loss.npy", history2.history['val_loss'])
np.save("processed_data_m2/history_acc.npy", history2.history['accuracy'])
np.save("processed_data_m2/history_val_acc.npy", history2.history['val_accuracy'])

print("\n" + "=" * 70)
print(" ENTRENAMIENTO COMPLETO - Ambos modelos listos")
print("=" * 70)
