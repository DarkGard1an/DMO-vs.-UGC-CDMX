# Análisis Comparativo de la Imagen Turística de la CDMX: DMO vs. UGC
**Proyecto Final de Procesamiento de Lenguaje Natural y Minería de Texto**

Este repositorio contiene el pipeline científico integral para contrastar la **imagen proyectada** por la Organización de Gestión de Destino (DMO: Secretaría de Turismo de la Ciudad de México - SECTUR) frente a la **imagen percibida** por los visitantes en plataformas digitales de contenido generado por usuarios (UGC: TripAdvisor, Reddit e Instagram).

---

## 📋 Resumen del Proyecto y Hallazgos Principales

A partir de un corpus unificado de **23,247 documentos**, se implementó un flujo reproducible de analítica de texto que resuelve las principales brechas discursivas entre la autoridad turística y los visitantes:

1. **Brecha de Precios y Presupuesto:** Los turistas en foros (Reddit: 35.68%, TripAdvisor: 25.56%) debaten activamente tarifas de taquilla, costos de acceso, transporte y tipos de cambio ante la falta de orientación oficial en las guías de la DMO (16.20%, restringida a recomendaciones de comida callejera informal).
2. **Brecha Afectiva e Hiperpositivismo:** La DMO proyecta una narrativa 93.4% positiva y 65.6% neutral-descriptiva, omitiendo la fricción operativa que reportan los viajeros.
3. **Fricciones Operativas Identificadas:** El descontento de los visitantes no proviene del patrimonio cultural ni de la gastronomía (altamente valorados en más de un 90%), sino de fallas logísticas: filas de más de 2 horas en parques de atracciones masivas (Six Flags) y saturación en taquillas/reventa en recintos icónicos (Museo Frida Kahlo / Bellas Artes).
4. **Afinidad Semántica Formal:** TripAdvisor muestra la mayor alineación discursiva con la DMO (63.02% de similitud coseno / distancia formal de 0.3698), mientras que Reddit habita un universo temático distante (25.60% de afinidad / distancia formal de 0.7440 / JSD = 0.2319).

---

## 🔬 Fundamentación Metodológica

El pipeline incorpora decisiones rigurosas de ingeniería de datos para superar las limitaciones de aproximaciones superficiales:

* **Normalización Lingüística (Unicode NFKD):** Homogeneización de caracteres diacríticos a bajo nivel para resolver inconsistencias de codificación (OCR de SECTUR vs. foros web), con un enmascaramiento estricto de la letra `ñ` para evitar que colapse en `n` (*año* vs. *ano*).
* **Control del Sesgo de Longitud (*Length Bias*) en Outliers:** Las guías de SECTUR promedian 146.8 palabras por texto frente a 26.3 palabras en TripAdvisor. Para evitar que *Isolation Forest* expulsara erróneamente al 28.9% de los textos oficiales por su extensión, se aplicó reducción LSA a 50 dimensiones con **normalización vectorial $L_2$**, estabilizando la tasa de anomalías en un 5.0% homogéneo (DMO: 3.30%).
* **Polaridad Calibrada con Regla Costo-Beneficio:** Clasificación en 3 clases ponderando colocaciones evaluativas como *"vale la pena"*, evitando categorizarlas como quejas por la palabra *"pena"*.
* **Modelado de Tópicos con Selección Experimental ($K=4$ en NMF):** Búsqueda en rejilla (*Grid Search*) que evalúa el compromiso entre el error residual de Frobenius y la diversidad léxica inter-tópicos. Se sustenta cada factor extrayendo el documento real más cercano al centroide factorial ($d^* = \arg\max_d W[d, k]$), sin imponer etiquetas forzadas a mano.
* **Eje 'Precio / Valor / Costo' Adaptativo:** Detección híbrida (léxica + semántica latente) con corte en el **Percentil 90 empírico** de similitud LSA, superando los umbrales rígidos arbitrarios.
* **Distancia Semántica Formal y JSD:** Medición de distancia angular $(1 - \cos(\theta))$ entre los vectores centroides $\boldsymbol{\mu}_s$ en $\mathbb{R}^{50}$ y Divergencia de Jensen-Shannon sobre distribuciones temáticas.
* **Espacio Semántico 2D con Codificación Redundante:** Proyección UMAP interactiva accesible para daltonismo con variación simultánea de color y forma geométrica (DMO: Diamante, TripAdvisor: Círculo, Reddit: Cuadrado, Instagram: Triángulo).
* **Matriz Decisional SECTUR (Importance-Performance Analysis):** Cuatro cuadrantes estratégicos de política pública: *Replantear* (alcaldías periféricas), *Incorporar* (tarifas oficiales), *Atender* (filas y taquillas) y *Mantener* (gastronomía y muralismo cívico).

---

## 📁 Estructura del Repositorio

```text
├── README.md                           # Documentación técnica y guía de ejecución
├── requirements.txt                    # Dependencias mínimas reproducibles
├── .gitignore                          # Exclusiones de archivos temporales
├── proyecto_final_avanzado.py          # Script CLI principal del pipeline
├── preparar_unified.py                 # Script para generar unified.csv desde las 4 fuentes
├── unified.csv                         # Corpus consolidado de 23,247 registros
└── resultados/                         # Entregables generados por el pipeline
    ├── reporte_interactivo.html        # Dashboard web integral con visualizador interactivo
    ├── scatter_interactivo_dmo_vs_turistas.html
    ├── reporte_ejecutivo_brechas.txt   # Reporte técnico cuantitativo en texto
    ├── afinidad_semantica_dmo.png
    ├── distribucion_sentimiento_3clases.png
    ├── mencion_concepto_precio.png
    ├── outliers_detection_breakdown.png
    ├── scatter_espacio_semantico_dmo_vs_turistas.png
    └── topicos_pos_vs_neg_6paneles.png
```

---

## ⚙️ Instalación y Requisitos

El proyecto está diseñado para ejecutarse de manera ligera en cualquier entorno Python 3.10+ (local o Google Colab):

```bash
pip install -r requirements.txt
```

### Contenido de `requirements.txt`
```text
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.2.0
scipy>=1.10.0
matplotlib>=3.7.0
plotly>=5.15.0
umap-learn>=0.5.3
```

---

## 🚀 Guía de Ejecución (CLI)

### Paso 1: Consolidación del Corpus (si se parte de los CSVs originales)
Si se dispone de los 4 archivos fuentes (`sectur.csv`, `TripAdvisor.csv`, `redditcdmx.csv`, `instaUGC.csv`):
```bash
python preparar_unified.py
```
*Genera `unified.csv` con las columnas estandarizadas `comment` y `source`.*

### Paso 2: Ejecución del Pipeline Avanzado
```bash
python proyecto_final_avanzado.py \
  --csv unified.csv \
  --comment_col comment \
  --source_col source \
  --dmo_label dmo \
  --lang es \
  --title "CDMX: Imagen DMO vs Percibida" \
  --palette cividis \
  --k_topicos auto \
  --out_dir ./resultados
```

### Parámetros Disponibles:
* `--csv` / `--data`: Ruta al archivo CSV unificado (Requerido).
* `--comment_col`: Nombre de la columna de texto (Requerido).
* `--source_col`: Nombre de la columna que identifica la plataforma (Requerido).
* `--dmo_label`: Etiqueta asignada a la DMO (Default: `'dmo'`).
* `--lang`: Idioma principal de análisis (Default: `'es'`).
* `--title`: Título para reportes y visualizaciones.
* `--palette`: Paleta de color accesible (Default: `'cividis'`).
* `--k_topicos`: Número de tópicos por polaridad (`'auto'` para Grid Search experimental o número entero fijo).
* `--out_dir`: Carpeta donde se guardan los reportes y figuras (Default: `'./resultados'`).

---

## 📊 Visualización de Entregables

Una vez finalizada la ejecución:
* Abra `resultados/reporte_interactivo.html` en cualquier navegador web para interactuar con la **Matriz Decisional de la SECTUR**, el **Scatter Plot 2D de UMAP**, las tablas de **Distancia Semántica Formal** y las tarjetas de **Tópicos Centroidales**.

### Contacto
Sergio Ramos Ramirez Darkgrd1an@hotmail.com
* Estudiante de la Licenciatura en Ingenieria de Datos e Inteligencia Artificial
