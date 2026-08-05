import { useState } from 'react';
import './App.css';

function App() {
  // Estado del formulario de cotizacion (Modelo 1)
  const [formData, setFormData] = useState({
    tipo_estudio: '',
    metodologia_tecnica: '',
    alcance: '',
    nivel_dificultad: '',
    pais: '',
    cliente: 'CLIENTE_001',
    anio: 2026,
    n_paises: 1,
    multipais: 0,
    horas_presupuestadas: '',
    personas_presupuestadas: '',
    duracion_plan_semanas: '',
    pct_aporte_fijos_presupuestado: 46,
    pct_impuesto: 10,
    pct_ganancia_objetivo: '',
  });

  // Estado del formulario de seguimiento (Modelo 2)
  const [seguimiento, setSeguimiento] = useState({
    pct_avance_plan: '',
    pct_avance_real: '',
    horas_plan_acumuladas: '',
    horas_real_acumuladas: '',
    costo_plan_acumulado_cop: '',
    costo_real_acumulado_cop: '',
    presupuesto_consumido_pct: '',
    indice_desempeno_costos_cpi: '',
    desviacion_proyectada_pct: '',
  });

  const [predictedPrice, setPredictedPrice] = useState(null);
  const [overrunResult, setOverrunResult] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [isLoadingM2, setIsLoadingM2] = useState(false);
  const [activeTab, setActiveTab] = useState('cotizador');

  const handleInputChange = (e) => {
    const { name, value } = e.target;
    let updates = { [name]: value };

    // Auto-calcular multipais
    if (name === 'n_paises') {
      updates.multipais = Number(value) > 1 ? 1 : 0;
      if (Number(value) > 1) updates.pais = 'MULTIPAÍS';
    }

    setFormData((prev) => ({ ...prev, ...updates }));
  };

  const handleSeguimientoChange = (e) => {
    const { name, value } = e.target;
    setSeguimiento((prev) => ({ ...prev, [name]: value }));
  };

  // Modelo 1: Predecir precio
  const handleCalculate = async (e) => {
    e.preventDefault();
    setIsLoading(true);
    setPredictedPrice(null);

    try {
      const payload = {
        ...formData,
        anio: Number(formData.anio),
        n_paises: Number(formData.n_paises),
        multipais: Number(formData.multipais),
        horas_presupuestadas: Number(formData.horas_presupuestadas),
        personas_presupuestadas: Number(formData.personas_presupuestadas),
        duracion_plan_semanas: Number(formData.duracion_plan_semanas),
        pct_aporte_fijos_presupuestado: Number(formData.pct_aporte_fijos_presupuestado) / 100,
        pct_impuesto: Number(formData.pct_impuesto) / 100,
        pct_ganancia_objetivo: Number(formData.pct_ganancia_objetivo) / 100,
      };

      const res = await fetch('http://localhost:8000/predict-price', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) throw new Error('Error del servidor');
      const data = await res.json();

      const formatter = new Intl.NumberFormat('es-CO', {
        style: 'currency',
        currency: 'COP',
        minimumFractionDigits: 0,
      });

      setPredictedPrice(formatter.format(data.precio_sugerido_cop));
    } catch (err) {
      console.error(err);
      setPredictedPrice('Error de conexion');
    } finally {
      setIsLoading(false);
    }
  };

  // Modelo 2: Predecir sobrecosto
  const handleOverrun = async (e) => {
    e.preventDefault();
    setIsLoadingM2(true);
    setOverrunResult(null);

    try {
      const payload = {};
      for (const key in seguimiento) {
        let val = Number(seguimiento[key]);
        if (key.includes('pct') || key === 'indice_desempeno_costos_cpi') {
          // Si el usuario ingresó > 1 (ej: 60), asumimos que quiso decir 60%
          if (val > 1) {
            val = val / 100;
          }
        }
        payload[key] = val;
      }

      const res = await fetch('http://localhost:8000/predict-overrun', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) throw new Error('Error del servidor');
      const data = await res.json();
      setOverrunResult(data);
    } catch (err) {
      console.error(err);
      setOverrunResult({ riesgo: 'Error', probabilidad_sobrecosto: 0 });
    } finally {
      setIsLoadingM2(false);
    }
  };

  return (
    <>
      <div className="bg-shape shape1"></div>
      <div className="bg-shape shape2"></div>
      <div className="bg-shape shape3"></div>

      <div className="app-container">
        <header className="header">
          <h1>Rakamandaca AI</h1>
          <p>Cotizador Inteligente impulsado por Deep Learning</p>
          <p className="subtitle">Samsung Innovation Campus 2026 - Capstone Project</p>
        </header>

        {/* Tabs */}
        <div className="tab-bar">
          <button
            className={`tab-btn ${activeTab === 'cotizador' ? 'active' : ''}`}
            onClick={() => setActiveTab('cotizador')}
          >
            Cotizador de Precios
          </button>
          <button
            className={`tab-btn ${activeTab === 'riesgo' ? 'active' : ''}`}
            onClick={() => setActiveTab('riesgo')}
          >
            Predictor de Sobrecostos
          </button>
        </div>

        {/* ============ TAB 1: COTIZADOR ============ */}
        {activeTab === 'cotizador' && (
          <div className="glass-card">
            <h2 className="card-title">Modelo 1: Prediccion del Precio Cotizado</h2>
            <p className="card-desc">Ingrese las variables del proyecto para obtener el precio optimo sugerido por la IA.</p>

            <form onSubmit={handleCalculate}>
              <div className="form-grid">
                <div className="input-group">
                  <label>Tipo de Estudio</label>
                  <select name="tipo_estudio" value={formData.tipo_estudio} onChange={handleInputChange} required>
                    <option value="" disabled>Seleccione</option>
                    <option value="Exploratorio">Exploratorio</option>
                    <option value="Diagnóstico">Diagnostico</option>
                    <option value="Iteración">Iteracion</option>
                    <option value="Conceptualización">Conceptualizacion</option>
                    <option value="JTBD">JTBD</option>
                    <option value="Sniff Test">Sniff Test</option>
                    <option value="Desk Research">Desk Research</option>
                    <option value="Taller o Círculo de Calidad">Taller o Circulo de Calidad</option>
                    <option value="Logística - Reclutamiento e Incentivos">Logistica - Reclutamiento e Incentivos</option>
                    <option value="Otro o Sin clasificar">Otro o Sin clasificar</option>
                  </select>
                </div>

                <div className="input-group">
                  <label>Metodologia Tecnica</label>
                  <select name="metodologia_tecnica" value={formData.metodologia_tecnica} onChange={handleInputChange} required>
                    <option value="" disabled>Seleccione</option>
                    <option value="Focus Group">Focus Group</option>
                    <option value="Entrevistas">Entrevistas</option>
                    <option value="Encuesta">Encuesta</option>
                    <option value="Triadas">Triadas</option>
                    <option value="Mini Focus">Mini Focus</option>
                    <option value="Panel">Panel</option>
                    <option value="Etnografía o In-Home Visit">Etnografia o In-Home Visit</option>
                    <option value="No aplica">No aplica</option>
                  </select>
                </div>

                <div className="input-group">
                  <label>Alcance del Proyecto</label>
                  <select name="alcance" value={formData.alcance} onChange={handleInputChange} required>
                    <option value="" disabled>Seleccione</option>
                    <option value="Básico">Basico</option>
                    <option value="Estándar">Estandar</option>
                    <option value="Complejo">Complejo</option>
                  </select>
                </div>

                <div className="input-group">
                  <label>Nivel de Dificultad</label>
                  <select name="nivel_dificultad" value={formData.nivel_dificultad} onChange={handleInputChange} required>
                    <option value="" disabled>Seleccione</option>
                    <option value="Baja">Baja</option>
                    <option value="Media">Media</option>
                    <option value="Alta">Alta</option>
                    <option value="Muy alta">Muy alta</option>
                  </select>
                </div>

                <div className="input-group">
                  <label>Pais del Cliente</label>
                  <select name="pais" value={formData.pais} onChange={handleInputChange} required>
                    <option value="" disabled>Seleccione</option>
                    <option value="CO">Colombia (CO)</option>
                    <option value="MX">Mexico (MX)</option>
                    <option value="PE">Peru (PE)</option>
                    <option value="AR">Argentina (AR)</option>
                    <option value="EC">Ecuador (EC)</option>
                    <option value="DO">Rep. Dominicana (DO)</option>
                    <option value="US">Estados Unidos (US)</option>
                    <option value="CR">Costa Rica (CR)</option>
                    <option value="MULTIPAÍS">Multipais</option>
                  </select>
                </div>

                <div className="input-group">
                  <label>Numero de Paises</label>
                  <input type="number" name="n_paises" min="1" max="5" value={formData.n_paises} onChange={handleInputChange} required />
                </div>

                <div className="input-group">
                  <label>Horas Presupuestadas</label>
                  <input type="number" name="horas_presupuestadas" min="1" placeholder="Ej: 120" value={formData.horas_presupuestadas} onChange={handleInputChange} required />
                </div>

                <div className="input-group">
                  <label>Personas Presupuestadas</label>
                  <input type="number" name="personas_presupuestadas" min="1" max="15" placeholder="Ej: 4" value={formData.personas_presupuestadas} onChange={handleInputChange} required />
                </div>

                <div className="input-group">
                  <label>Duracion (Semanas)</label>
                  <input type="number" name="duracion_plan_semanas" min="1" max="40" placeholder="Ej: 8" value={formData.duracion_plan_semanas} onChange={handleInputChange} required />
                </div>

                <div className="input-group">
                  <label>Margen Objetivo (0-100%)</label>
                  <input type="number" name="pct_ganancia_objetivo" min="15" max="40" step="0.1" placeholder="Ej: 25" value={formData.pct_ganancia_objetivo} onChange={handleInputChange} required />
                </div>

                <div className="input-group">
                  <label>% Aporte Fijos (0-100%)</label>
                  <input type="number" name="pct_aporte_fijos_presupuestado" min="40" max="48" step="0.1" value={formData.pct_aporte_fijos_presupuestado} onChange={handleInputChange} required />
                </div>

                <div className="input-group">
                  <label>% Impuesto (0-100%)</label>
                  <input type="number" name="pct_impuesto" min="10" max="11.5" step="0.1" value={formData.pct_impuesto} onChange={handleInputChange} required />
                </div>
              </div>

              <button type="submit" className="btn-primary" disabled={isLoading}>
                {isLoading ? 'Procesando con IA...' : 'Calcular Precio Optimo'}
              </button>
            </form>

            {predictedPrice && !isLoading && (
              <div className="result-section">
                <div className="result-label">Precio Cotizado Sugerido por la IA</div>
                <div className="result-box">
                  <div className="result-value">{predictedPrice}</div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ============ TAB 2: RIESGO DE SOBRECOSTO ============ */}
        {activeTab === 'riesgo' && (
          <div className="glass-card">
            <h2 className="card-title">Modelo 2: Predictor de Riesgo de Sobrecosto</h2>
            <p className="card-desc">Ingrese los indicadores de seguimiento del proyecto para predecir el riesgo de sobrecosto.</p>

            <form onSubmit={handleOverrun}>
              <div className="form-grid">
                <div className="input-group">
                  <label>% Avance Planificado</label>
                  <input type="number" name="pct_avance_plan" step="0.1" placeholder="Ej: 40" value={seguimiento.pct_avance_plan} onChange={handleSeguimientoChange} required />
                </div>
                <div className="input-group">
                  <label>% Avance Real</label>
                  <input type="number" name="pct_avance_real" step="0.1" placeholder="Ej: 35" value={seguimiento.pct_avance_real} onChange={handleSeguimientoChange} required />
                </div>
                <div className="input-group">
                  <label>Horas Plan Acumuladas</label>
                  <input type="number" name="horas_plan_acumuladas" placeholder="Ej: 120" value={seguimiento.horas_plan_acumuladas} onChange={handleSeguimientoChange} required />
                </div>
                <div className="input-group">
                  <label>Horas Reales Acumuladas</label>
                  <input type="number" name="horas_real_acumuladas" placeholder="Ej: 140" value={seguimiento.horas_real_acumuladas} onChange={handleSeguimientoChange} required />
                </div>
                <div className="input-group">
                  <label>Costo Plan Acumulado (COP)</label>
                  <input type="number" name="costo_plan_acumulado_cop" placeholder="Ej: 5000000" value={seguimiento.costo_plan_acumulado_cop} onChange={handleSeguimientoChange} required />
                </div>
                <div className="input-group">
                  <label>Costo Real Acumulado (COP)</label>
                  <input type="number" name="costo_real_acumulado_cop" placeholder="Ej: 5800000" value={seguimiento.costo_real_acumulado_cop} onChange={handleSeguimientoChange} required />
                </div>
                <div className="input-group">
                  <label>Presupuesto Consumido (%)</label>
                  <input type="number" name="presupuesto_consumido_pct" step="0.1" placeholder="Ej: 55" value={seguimiento.presupuesto_consumido_pct} onChange={handleSeguimientoChange} required />
                </div>
                <div className="input-group">
                  <label>Indice CPI</label>
                  <input type="number" name="indice_desempeno_costos_cpi" step="0.01" placeholder="Ej: 0.92" value={seguimiento.indice_desempeno_costos_cpi} onChange={handleSeguimientoChange} required />
                </div>
                <div className="input-group">
                  <label>Desviacion Proyectada (%)</label>
                  <input type="number" name="desviacion_proyectada_pct" step="0.1" placeholder="Ej: 8" value={seguimiento.desviacion_proyectada_pct} onChange={handleSeguimientoChange} required />
                </div>
              </div>

              <button type="submit" className="btn-primary btn-risk" disabled={isLoadingM2}>
                {isLoadingM2 ? 'Analizando riesgo...' : 'Evaluar Riesgo de Sobrecosto'}
              </button>
            </form>

            {overrunResult && !isLoadingM2 && (
              <div className="result-section">
                <div className="result-label">Resultado del Analisis de Riesgo</div>
                <div className={`result-box risk-${overrunResult.riesgo.toLowerCase()}`}>
                  <div className="risk-level">{overrunResult.riesgo}</div>
                  <div className="risk-prob">
                    Probabilidad de sobrecosto: {(overrunResult.probabilidad_sobrecosto * 100).toFixed(1)}%
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        <footer className="footer">
          <p>Desarrollado con TensorFlow y Keras | Samsung Innovation Campus 2026</p>
        </footer>
      </div>
    </>
  );
}

export default App;
