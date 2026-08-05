# Rakamandaca AI - Cotizador Inteligente con Deep Learning

> Proyecto Capstone - Samsung Innovation Campus 2026  
> Reto 5: Rakamandaca Operaciones y Finanzas

## Descripcion del Proyecto

Rakamandaca AI es un cotizador interno inteligente que permite al equipo de Rakamandaca calcular las tarifas de sus servicios de forma agil, consistente y rentable. Utiliza **Redes Neuronales Profundas (DNN)** construidas con **TensorFlow y Keras** para:

1. **Predecir el precio optimo de cotizacion** a partir de 15 variables operativas del proyecto.
2. **Detectar riesgo de sobrecosto** durante la ejecucion de proyectos, usando 9 indicadores de seguimiento.

## Tecnologias Utilizadas

- **Python 3.11** - Lenguaje principal
- **TensorFlow 2.21 / Keras** - Redes Neuronales Profundas
- **Scikit-Learn** - Preprocesamiento (StandardScaler, OneHotEncoder, ColumnTransformer)
- **Pandas / NumPy** - Manipulacion y analisis de datos
- **FastAPI** - Backend API REST
- **React.js (Vite)** - Frontend de la aplicacion web

## Estructura del Proyecto

```
Rakamandaca_AI/
├── data/
│   └── cotizaciones_rakamandaka_ajustada_para_modelos_v2.xlsx
├── notebooks/
│   ├── 1_Data_Preprocessing.py      # Limpieza, codificacion y transformacion de datos
│   ├── 2_Model_Training.py          # Entrenamiento de Modelo 1 (Precio) y Modelo 2 (Sobrecostos)
│   └── 3_Model_Optimized.py         # Optimizacion avanzada del Modelo 1
├── api/
│   ├── main.py                      # Servidor FastAPI con 2 endpoints
│   ├── modelo_precio.keras          # Modelo 1 entrenado (Regresion)
│   └── modelo_sobrecosto.keras      # Modelo 2 entrenado (Clasificacion)
├── frontend/
│   ├── package.json
│   └── src/
│       ├── App.jsx                  # Interfaz React con 2 modulos
│       └── App.css                  # Estilos premium (Glassmorphism)
├── docs/
│   └── video_presentacion.md        # Enlace al video de presentacion
├── README.md
├── requirements.txt
└── .gitignore
```

## Resultados de los Modelos

### Modelo 1: Prediccion del Precio Cotizado
- **Arquitectura:** DNN (512 → 256 → 128 → 64 → 32 → 1) con BatchNorm, Dropout y L2
- **R² Score:** 0.51 | **MAE:** $13.2M COP
- **Datos:** 4,000 cotizaciones historicas

### Modelo 2: Prediccion de Sobrecostos
- **Arquitectura:** DNN (128 → 64 → 32 → 1) con clasificacion binaria
- **Accuracy:** 89.56% | **F1-Score:** 0.90
- **Datos:** 24,000 registros de seguimiento operativo

## Como Ejecutar el Proyecto

### Requisitos Previos
- **Python 3.11** o superior (con la opcion "Add to PATH" activada)
- **Node.js v18** o superior
- **Git** instalado

### Paso 1: Clonar el repositorio
```bash
git clone https://github.com/TU_USUARIO/Rakamandaca_AI.git
cd Rakamandaca_AI
```

### Paso 2: Crear el entorno virtual de Python
```bash
python -m venv venv
```

Activar el entorno:
```bash
# Windows (PowerShell)
.\venv\Scripts\activate

# Linux / Mac
source venv/bin/activate
```

### Paso 3: Instalar dependencias de Python
```bash
pip install -r requirements.txt
```

Esto instalara: tensorflow, scikit-learn, pandas, numpy, fastapi, uvicorn, openpyxl, joblib, pydantic.

### Paso 4: Ejecutar el preprocesamiento y entrenamiento
```bash
cd notebooks
python 1_Data_Preprocessing.py
python 2_Model_Training.py
python 3_Model_Optimized.py
cd ..
```

**Nota:** Este paso puede tomar entre 3 a 10 minutos dependiendo de la maquina. Los modelos entrenados se guardaran automaticamente en la carpeta `api/`.

### Paso 5: Iniciar el Backend (API)
En una terminal, ejecutar:
```bash
cd api
uvicorn main:app --reload
```

Verificar que el servidor este corriendo abriendo `http://localhost:8000` en el navegador. Debe mostrar:
```json
{"app": "Rakamandaca AI", "version": "2.0.0", "modelos": {"precio": true, "sobrecosto": true}}
```

### Paso 6: Instalar e iniciar el Frontend
En **otra terminal** (sin cerrar la anterior), ejecutar:
```bash
cd frontend
npm install
npm run dev
```

### Paso 7: Abrir la aplicacion
Ir a `http://localhost:5173/` en el navegador.

La interfaz tiene 2 modulos:
- **Cotizador de Precios:** Ingrese las variables del proyecto y obtenga el precio sugerido por la IA.
- **Predictor de Sobrecostos:** Ingrese los indicadores de seguimiento y obtenga el nivel de riesgo.

## Video de Presentacion

El video de presentacion del proyecto esta disponible en:  
**[Enlace al video](PEGAR_ENLACE_AQUI)**

## Consideraciones Eticas

- Los datos son sinteticos y anonimizados. No contienen informacion personal real.
- Las predicciones son sugerencias que deben ser revisadas por un humano.
- Se evaluo el modelo para detectar posibles sesgos en las predicciones.

## Autor

- **Yeiner Aguirre** - Samsung Innovation Campus 2026
