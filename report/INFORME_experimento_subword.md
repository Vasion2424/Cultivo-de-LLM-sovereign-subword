# Informe del experimento de crecimiento con tokenizador BPE subword (etapaCFULL)

> Documento generado a partir de los archivos del proyecto (`sovereign_growing_subword.py`, `comandos.txt`, `checkpoints/etapaCFULL.metrics.json` y `checkpoints/etapaCFULL.growth_history.json`). Todas las cifras proceden de esos archivos o del resumen `reporte/img/resumen_metricas.md`, que a su vez se genera a partir de ellos. El campo JSON de origen se indica cuando es relevante.

## 1. Resumen ejecutivo

Se entrenó un modelo de lenguaje a nivel de byte con un tokenizador BPE de subpalabras (vocabulario de 1024 tokens) cuya arquitectura **crece durante el entrenamiento**: parte de una FFN de capacidad 32, profundidad 1, `d_model` 32, 2 cabezas y contexto 256, y termina en capacidad 96, profundidad 4, `d_model` 80, 5 cabezas y contexto 864 tras **12 eventos de crecimiento** (anchura, profundidad, atención y contexto).

Cifras principales:

- **Pérdida de validación en el holdout del 5 % de `data1.txt`:** 3.5237 en el paso 32 400 (inicio de la etapa 2, referencia del control de cultivo) → 3.5045 en el paso 33 400. En `data1_val.txt`: 3.5672 → 3.5443 (mismo punto de referencia).
- **Entrenamiento y validación a lo largo de todo el historial:** `train_loss` por paso de **7.1554** (paso 1) a **3.2286** (paso 33 600); `val_loss` de **5.6712** (paso 200) a **3.5045** (paso 33 400), que además es el mejor `val_loss` registrado. El `train_loss` por paso se calcula sobre un único lote de 2 secuencias y por eso es ruidoso (sección 5.3).
- **Macro validation score** (menor es mejor): 0.99407 en el paso 33 400, un 0.6 % por debajo de la referencia del paso 32 400.
- **Hallazgo principal:** en los 9 crecimientos de anchura, profundidad y atención, el `val_loss` bajó entre 0.0029 y 0.0113 en los 200 pasos siguientes, pero el modelo sin crecer también bajaba entre 0.0014 y 0.0108 en ventanas equivalentes; estos datos no permiten atribuir esa mejora al crecimiento. Los 3 crecimientos de contexto, en cambio, subieron el `val_loss` entre 0.0860 y 0.1159 en los 200 pasos siguientes (secciones 5.4 y 6, hallazgo 1).
- **Parada:** el último guardado es el paso 33 400 de los 100 000 pasos pedidos en el comando. El motivo de parada no consta en los archivos: `stop_reason` es `null` en `metrics.json` y ese archivo no contiene las claves de la salida final.

## 2. Objetivo e hipótesis

**Objetivo.** Comprobar si un modelo pequeño con arquitectura creciente, entrenado sobre un tokenizador BPE de subpalabras, puede mejorar su pérdida de validación de forma medible mediante reglas de crecimiento y control de cultivo, sin fijar la arquitectura de antemano.

**Hipótesis (formulación de trabajo).**
1. Cuando el modelo muestra presión de capacidad (`capacity_pressure` en el historial de crecimiento), ampliar la arquitectura reduce la pérdida de validación frente a seguir entrenando la arquitectura actual.
2. Tras suficientes crecimientos, las mejoras se vuelven marginales y el control de paciencia (`--early-stop-patience-evals`, 30 por defecto) debería detener el cultivo.

El historial permite evaluar la hipótesis 1 con una comparación directa: hay validación cada 200 pasos, justo antes (paso E) y justo después (paso E+200) de cada uno de los 12 eventos (sección 5.4). Con estos datos la hipótesis 1 no queda demostrada (hallazgo 1). La hipótesis 2 no se verifica por completo: las mejoras sí se volvieron marginales, pero el control de paciencia no llegó a activarse.

## 3. Metodología

### 3.1 Arquitectura creciente

El modelo (`MiniLM`) está formado por embeddings de token y posición, bloques Transformer con atención multicabeza y una FFN esparcida (`SovereignFFN`) cuyos nodos se crean y se podan según reglas de uso (`SovereignRules`). Los tipos de crecimiento registrados son:

- **width**: aumenta la capacidad de la FFN (número de nodos).
- **depth**: añade un bloque Transformer.
- **attention**: aumenta `d_model` y/o el número de cabezas.
- **context**: aumenta la longitud máxima de contexto.

Los tipos se alternan en orden rotativo (anchura, profundidad, atención, contexto) entre los que aún están permitidos (`expand_model`). Un crecimiento se considera tras estancamiento de 4 evaluaciones con presión de capacidad, o tras un plateau persistente de 8 evaluaciones; después de cada crecimiento se esperan 8 evaluaciones antes del siguiente (`--post-growth-grace-evals`).

Cada crecimiento conserva los pesos compatibles. Los nuevos nodos de la FFN y los nuevos bloques arrancan en cero o con salida neutra, según el código. Las filas nuevas de la tabla de posiciones al aumentar el contexto no se ponen a cero: conservan la inicialización por defecto de `nn.Embedding` (`expand_geometry`). Este detalle podría influir en el efecto de los crecimientos de contexto; no está verificado (ver hallazgo 1).

### 3.2 Tokenizador

Tokenizador BPE a nivel de byte (`ByteLevelBPETokenizer`), sin dependencias externas:

- Los IDs 0–255 representan bytes UTF-8 (fallback universal).
- El texto se presegmenta con una expresión regular que separa espacios, palabras, guiones bajos, signos y símbolos.
- Se aprenden fusiones (merges) hasta un vocabulario objetivo de **1024** (`vocab_size` en la configuración final).
- El tokenizador se guarda junto al checkpoint (`checkpoints/etapaCFULL.pt.tokenizer.json`).

### 3.3 Datos y evaluación

- **Entrenamiento:** `datos/data1.txt`. El código usa el 95 % inicial del texto para entrenar y el 5 % final como holdout (`split_bytes`).
- **Validación:** `datos/data1_val.txt`. Aparece solo en las cinco evaluaciones de `cultivation_control.evaluation_history` (pasos 32 600–33 400); no forma parte de las entradas de `val_loss` del historial.
- **`train_loss` por paso:** pérdida de un lote de 2 secuencias de longitud igual al contexto vigente, muestreadas al azar.
- **Sonda de entrenamiento** (`train_probe_loss_at_save`): pérdida media (`evaluate()`) sobre los últimos hasta 8 192 tokens del tramo de entrenamiento. Es una evaluación completa, no un lote, y está dentro de la muestra de entrenamiento.
- **`val_loss` (holdout):** pérdida media (`evaluate()`) sobre todo el holdout, en fragmentos no solapados de longitud igual al contexto. No es un lote ni una muestra.
- **Métricas:** pérdida de entropía cruzada por token en cada dominio, y el *macro validation score*: la media de los ratios `pérdida actual / pérdida de referencia` por dominio, más una penalización (×0,25) por la parte de regresión que supera el 10 % respecto al mejor valor del dominio (`--retention-tolerance`).
- **Frecuencia:** el `val_loss` se mide cada 200 pasos (`EVAL_INTERVAL`); el historial registra el `train_loss` cada 20 pasos.

### 3.4 Comandos utilizados

Comandos del experimento, tomados de `comandos.txt` (líneas 1–3). La ruta del ejecutable de Python se ha sustituido por `python`:

```bat
python sovereign_growing_subword.py --dataset datos/data1.txt --steps 100000 --out checkpoints\etapaCFULL.pt --autosave-interval 1000 --eval-dataset datos\data1_val.txt

python sovereign_growing_subword.py --chat --checkpoint checkpoints\etapaCFULL.pt

python sovereign_growing_subword.py --dataset datos\data1.txt --steps 100000 --checkpoint checkpoints\etapaCFULL.pt --out checkpoints\etapaCFULL.pt --autosave-interval 1000 --eval-dataset datos\data1_val.txt
```

La primera línea es el entrenamiento inicial, la segunda abre el modo chat sobre el checkpoint y la tercera reanuda el entrenamiento desde el mismo checkpoint. Las líneas posteriores de `comandos.txt` pertenecen a otro experimento (escalado) y no se incluyen aquí.

## 4. Etapas del entrenamiento

El historial (`stages` en `etapaCFULL.growth_history.json`) registra dos etapas, ambas con la etiqueta `data1`. Las rutas de datos de las dos etapas son distintas (carpetas diferentes) y no se transcriben aquí.

| Etapa | Paso de inicio | Fecha de inicio (`started_at`) | Capacidad | Profundidad | d_model | Cabezas | Contexto |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 2026-10-18 01:13:03 | 32 | 1 | 32 | 2 | 256 |
| 2 | 32 400 | 2026-11-29 11:03:02 | 96 | 4 | 80 | 5 | 864 |

Los 12 eventos de crecimiento (`diagnosis.growth_events` en `etapaCFULL.metrics.json`; la clave `events` del historial contiene los mismos 12) ocurrieron en la etapa 1, entre los pasos 5 400 y 29 400. Ninguno aparece entre 29 400 y 32 400.

| # | Paso | Tipo | Cambio de arquitectura | Gap de generalización | Presión de capacidad | Ganancia de validación en plateau |
|---|---|---|---|---|---|---|
| 1 | 5 400 | width | capacidad 32 → 48 | −0.016783 | sí | 0.008018 |
| 2 | 7 000 | depth | profundidad 1 → 2 | −0.014750 | sí | 0.006501 |
| 3 | 8 600 | attention | d_model 32 → 48, cabezas 2 → 3 | −0.007713 | sí | 0.006114 |
| 4 | 10 800 | context | contexto 256 → 384 | −0.004269 | sí | 0.009704 |
| 5 | 12 600 | width | capacidad 48 → 64 | −0.003949 | sí | 0.008260 |
| 6 | 17 200 | depth | profundidad 2 → 3 | +0.003006 | no | 0.003589 |
| 7 | 19 000 | attention | d_model 48 → 64, cabezas 3 → 4 | +0.006941 | no | 0.003181 |
| 8 | 20 600 | context | contexto 384 → 576 | +0.007800 | no | 0.003585 |
| 9 | 24 400 | width | capacidad 64 → 96 | +0.009164 | no | 0.003439 |
| 10 | 26 000 | depth | profundidad 3 → 4 | +0.009921 | no | 0.002895 |
| 11 | 27 800 | attention | d_model 64 → 80, cabezas 4 → 5 | +0.013775 | no | 0.002103 |
| 12 | 29 400 | context | contexto 576 → 864 | +0.013742 | no | 0.003168 |

Definiciones (del código, `sovereign_growing_subword.py`): **presión de capacidad** = todas las reglas de bloque tienen ≥ 85 % de neuronas activas y ≥ 70 % usadas recientemente; **gap de generalización** = (`val_loss` − sonda de entrenamiento) / |sonda| (positivo: la validación queda por encima del entrenamiento); **ganancia de validación en plateau** = mejora relativa del macro score entre la cuarta evaluación anterior y la actual. Campos de la tabla: `diagnosis.growth_events` (`step`, `type`, `old_architecture`/`new_architecture`, `generalization_gap`, `capacity_pressure`, `validation_plateau_gain`). La presión de capacidad está activa en los cinco primeros crecimientos y desactivada desde el paso 17 200; en ese mismo paso el gap pasa de negativo a positivo.

## 5. Resultados

### 5.1 Métricas en el guardado final (paso 33 400)

| Métrica | Referencia (`initial_eval`, inicio de la etapa 2, paso 32 400) | Valor final (`current_eval`, paso 33 400) | Variación |
|---|---|---|---|
| Pérdida en holdout 5 % de `data1.txt` | 3.523727 | 3.504520 | −0.019207 (−0.55 %) |
| Pérdida en `data1_val.txt` | 3.567152 | 3.544289 | −0.022863 (−0.64 %) |
| Pérdida de entrenamiento en el guardado (`train_probe_loss_at_save`) | — | 3.424193 | — |
| Pérdida de validación en el guardado (`validation_loss_at_save`) | — | 3.504520 | — |
| Macro validation score (`macro_validation_score`) | 1.0 (por definición) | 0.994070 | −0.005930 |

**La referencia no es el inicio del entrenamiento.** `initial_eval` y `baseline_eval` tienen el valor 3.5237268739768544, que coincide exactamente con el `val_loss` del paso 32 400 del historial. El control de cultivo se reinició al reanudar, probablemente porque las claves de evaluación cambian entre etapas (`datos/…` en la etapa 1 y `datos\…` en la etapa 2) y el código reinicia el control cuando `eval_signature` no coincide. Por eso las variaciones de esta tabla cubren solo los pasos 32 400 → 33 400.

**Mejor checkpoint.**

- `best_step` = 33 400, con `best_macro_score` = 0.994070 (el mejor macro observado, aunque sea una mejora pequeña).
- `best_checkpoint_score` = 0.994379, que corresponde al paso 33 200. El checkpoint `checkpoints/etapaCFULL.best.pt` solo se reemplaza si el score mejora al menos 0.001 en valor absoluto (`--min-improvement`). La mejora del paso 33 400 (0.000309) no llega a ese umbral, así que el archivo conserva el estado del paso 33 200. Es el comportamiento del código, no una contradicción de los datos.

### 5.2 Evolución de la pérdida de validación en la ventana de evaluación (pasos 32 600–33 400)

Fuente: `checkpoints/etapaCFULL.metrics.json` → `cultivation_control.evaluation_history`.

| Paso | Macro score | Pérdida holdout | Pérdida `data1_val` |
|---|---|---|---|
| 32 600 | 0.998380 | 3.518963 | 3.560419 |
| 32 800 | 0.996706 | 3.512866 | 3.554649 |
| 33 000 | 0.995587 | 3.508743 | 3.550840 |
| 33 200 | 0.994379 | 3.505841 | 3.545156 |
| 33 400 | 0.994070 | 3.504520 | 3.544289 |

En esta ventana el `retention_penalty` es 0.0 en todos los registros, así que el macro score coincide con la media de los ratios.

### 5.3 Pérdida de entrenamiento y validación: inicio y final

Fuente: `reporte/img/resumen_metricas.md` (calculado desde `checkpoints/etapaCFULL.growth_history.json` y `checkpoints/etapaCFULL.metrics.json`).

| Métrica | Inicial | Final | Pasos |
|---|---|---|---|
| `train_loss` (por paso, lote de 2 secuencias) | 7.1554 | 3.2286 | paso 1 → paso 33 600 |
| `val_loss` (holdout, mejor valor registrado) | 5.6712 | 3.5045 | paso 200 → paso 33 400 |
| Sonda de entrenamiento (`train_probe`, evaluación completa) | 3.4663 | 3.4242 | paso 32 600 → paso 33 400 (primer y último registro del control; no es el inicio del entrenamiento) |

- El `train_loss` por paso se calcula sobre **un único lote** (2 secuencias) en cada paso registrado, por eso la curva cruda es muy ruidosa. El mínimo puntual de `train_loss` es 3.1710 y también es un valor de un solo lote. La curva suavizada de la figura 1 (EMA α = 0.1) es la referencia visual para la tendencia.
- El `val_loss` es el mejor registrado en el paso 33 400 (3.5045). El historial contiene 167 puntos con validación (pasos 200 a 33 400, cada 200 pasos).

**Figura 1.** Pérdida de entrenamiento y de validación a lo largo de todo el historial.

![](img/fig1_loss_train_val.png)

*Figura 1. Pérdida de entrenamiento y de validación en el historial (pasos 1 a 33 600). Azul claro: `train_loss` por paso (un lote); azul oscuro: la misma serie suavizada con EMA (α = 0.1). Puntos rojos: `val_loss` en el holdout, cada 200 pasos. Líneas grises discontinuas: los 12 eventos de crecimiento, etiquetados por tipo. Línea roja vertical: inicio de la etapa 2 (paso 32 400). Se aprecia la caída rápida de los primeros pasos y un descenso más lento después; los puntos de validación siguen la curva suavizada. En los tres eventos de contexto (pasos 10 800, 20 600 y 29 400) se ve un salto ascendente de los puntos de validación.*

**Figura 2.** Evolución de la arquitectura en cada evento de crecimiento.

![](img/fig2_crecimiento_arquitectura.png)

*Figura 2. Evolución de la arquitectura (campo `architecture` del historial) por escalones: capacidad 32 → 48 → 64 → 96; profundidad 1 → 2 → 3 → 4; `d_model` 32 → 48 → 64 → 80; cabezas de atención 2 → 3 → 4 → 5; contexto 256 → 384 → 576 → 864 tokens. Cada variable cambia en tres escalones, uno por evento de crecimiento de su tipo. Las líneas grises marcan los eventos y la línea roja el inicio de la etapa 2 (paso 32 400).*

**Figura 3.** Validación por evaluación de crecimiento (pasos 32 600–33 400).

![](img/fig3_validacion_por_crecimiento.png)

*Figura 3. Arriba a la izquierda: puntuación macro de validación en las cinco evaluaciones de la ventana (cociente frente a la referencia; la línea punteada marca 1.0; menor es mejor), que baja de 0.998380 a 0.994070. Arriba a la derecha: sonda de entrenamiento en las mismas evaluaciones, que baja de 3.466348 a 3.424193 con un repunte en el paso 33 200. Abajo: pérdida de validación por dominio, "inicial" (gris, `initial_eval`, correspondiente al paso 32 400) frente a "final" (azul, `current_eval`, paso 33 400): `data1.txt [holdout 5%]` 3.5237 → 3.5045 y `data1_val.txt` 3.5672 → 3.5443. El eje Y de las barras no empieza en cero, así que las diferencias son pequeñas.*

### 5.4 Efecto de cada crecimiento sobre el `val_loss`

**Método.** Para cada evento E se toma el `val_loss` del holdout en el paso E y en el paso E+200. En el código, la evaluación del paso E ocurre antes de decidir el crecimiento, así que el valor del paso E es la medición con la arquitectura anterior, y el del paso E+200 es la primera medición con la arquitectura nueva. Como control se usa el mismo cambio en la ventana previa E−200 → E, que no contiene ningún crecimiento y tiene la misma longitud. Por tanto:

- **Δ tras el evento** = `val_loss`(E+200) − `val_loss`(E)
- **Δ control** = `val_loss`(E) − `val_loss`(E−200)
- **Diferencia** = Δ tras el evento − Δ control. Un valor positivo indica que la validación bajó menos (o subió más) de lo que bajaba sin crecer.

Fuente: `checkpoints/etapaCFULL.growth_history.json` → `metrics[].val_loss` en los pasos indicados. Cifras en el holdout (`datos/data1.txt [holdout 5%]`), la única clave registrada en `domain_losses` de la etapa 1.

**Tabla 5.4a. Valores por evento** (`val_loss` en 4 decimales; paso exacto entre paréntesis)

| # | Paso E | Tipo y cambio | E−200 | E (antes del crecimiento) | E+200 (después) | Δ tras el evento | Δ control | Diferencia |
|---|---|---|---|---|---|---|---|---|
| 1 | 5 400 | anchura (cap. 32→48) | 4.1696 (5 200) | 4.1588 (5 400) | 4.1481 (5 600) | −0.0108 | −0.0108 | +0.0000 |
| 2 | 7 000 | profundidad (1→2) | 4.0932 (6 800) | 4.0842 (7 000) | 4.0775 (7 200) | −0.0067 | −0.0090 | +0.0023 |
| 3 | 8 600 | atención (d_model 32→48; cabezas 2→3) | 4.0243 (8 400) | 4.0160 (8 600) | 4.0047 (8 800) | −0.0113 | −0.0084 | −0.0029 |
| 4 | 10 800 | contexto (256→384) | 3.8877 (10 600) | 3.8764 (10 800) | 3.9624 (11 000) | +0.0860 | −0.0113 | +0.0973 |
| 5 | 12 600 | anchura (48→64) | 3.8645 (12 400) | 3.8542 (12 600) | 3.8472 (12 800) | −0.0069 | −0.0103 | +0.0034 |
| 6 | 17 200 | profundidad (2→3) | 3.7232 (17 000) | 3.7182 (17 200) | 3.7148 (17 400) | −0.0034 | −0.0050 | +0.0016 |
| 7 | 19 000 | atención (d_model 48→64; cabezas 3→4) | 3.6853 (18 800) | 3.6810 (19 000) | 3.6774 (19 200) | −0.0035 | −0.0043 | +0.0008 |
| 8 | 20 600 | contexto (384→576) | 3.6515 (20 400) | 3.6458 (20 600) | 3.7548 (20 800) | +0.1090 | −0.0057 | +0.1147 |
| 9 | 24 400 | anchura (64→96) | 3.6193 (24 200) | 3.6149 (24 400) | 3.6118 (24 600) | −0.0031 | −0.0044 | +0.0013 |
| 10 | 26 000 | profundidad (3→4) | 3.5888 (25 800) | 3.5853 (26 000) | 3.5824 (26 200) | −0.0029 | −0.0035 | +0.0006 |
| 11 | 27 800 | atención (d_model 64→80; cabezas 4→5) | 3.5589 (27 600) | 3.5574 (27 800) | 3.5515 (28 000) | −0.0059 | −0.0014 | −0.0045 |
| 12 | 29 400 | contexto (576→864) | 3.5305 (29 200) | 3.5271 (29 400) | 3.6430 (29 600) | +0.1159 | −0.0034 | +0.1193 |

**Tabla 5.4b. Resumen por fase y tipo de cambio** (medias de las columnas de la tabla 5.4a)

| Grupo | Eventos | Δ tras el evento (media) | Δ control (media) | Diferencia (media) |
|---|---|---|---|---|
| Con presión de capacidad (1–5) | 5 | +0.0101 | −0.0099 | +0.0200 |
| — sin cambio de contexto | 4 (#1, #2, #3, #5) | −0.0089 | −0.0096 | +0.0007 |
| — contexto | 1 (#4) | +0.0860 | −0.0113 | +0.0973 |
| Sin presión de capacidad (6–12) | 7 | +0.0294 | −0.0040 | +0.0334 |
| — sin cambio de contexto | 5 (#6, #7, #9, #10, #11) | −0.0038 | −0.0037 | ≈ 0 (−0.0000) |
| — contexto | 2 (#8, #12) | +0.1125 | −0.0046 | +0.1170 |

**Tabla 5.4c. Reparto de la caída total de `val_loss`** (de 5.6712 en el paso 200 a 3.5045 en el paso 33 400)

| Tramo | Desde | Hasta | Caída | Fracción de la caída total |
|---|---|---|---|---|
| Antes del primer crecimiento | 5.6712 (paso 200) | 4.1588 (paso 5 400) | −1.5124 | 69.8 % |
| Después del primer crecimiento | 4.1588 (paso 5 400) | 3.5045 (paso 33 400) | −0.6543 | 30.2 % |
| Total | 5.6712 (paso 200) | 3.5045 (paso 33 400) | −2.1667 | 100 % |

## 6. Hallazgos

1. **Efecto de los crecimientos sobre la validación (hipótesis 1).** Según la tabla 5.4:
   - **La validación baja tras los crecimientos de anchura, profundidad y atención, pero no hay evidencia de que lo causen.** En los 9 eventos sin cambio de contexto, el `val_loss` bajó en los 200 pasos siguientes, entre −0.0029 y −0.0113. En las mismas ventanas sin crecimiento también bajaba, entre −0.0014 y −0.0108. La diferencia media es +0.0007 en la fase con presión (4 eventos sin contexto) y ≈ 0 en la fase sin presión (5 eventos sin contexto), con valores individuales entre −0.0045 y +0.0034.
   - **Los 3 crecimientos de contexto empeoran la validación:** +0.0860 (paso 10 800), +0.1090 (paso 20 600) y +0.1159 (paso 29 400) en los 200 pasos siguientes.
   - **Fase con presión (eventos 1–5) frente a sin presión (6–12):** el Δ medio tras el evento es +0.0101 frente a +0.0294, pero ambos promedios están dominados por el contexto. Sin contexto, el Δ tras el evento es −0.0089 frente a −0.0038, y el control sin crecimiento es −0.0096 frente a −0.0037. En la fase con presión la validación bajaba algo más rápido, con o sin crecimiento.
   - **Reparto de la caída:** el 69.8 % de la caída total de `val_loss` (−1.5124 de −2.1667) ocurrió antes del primer crecimiento, y el 30.2 % (−0.6543) después.
   - **Conclusión sobre la hipótesis 1:** con estos datos no queda demostrada. La validación de los crecimientos de anchura, profundidad y atención no se distingue de su tendencia de entrenamiento en las mismas ventanas. Los crecimientos de contexto no reducen la validación; la elevan de forma clara. El resultado es negativo para el contexto y ambiguo para los demás tipos.
   - **Posible causa del salto de contexto (no verificada):** las filas nuevas de posición conservan la inicialización por defecto (sección 3.1), y el tamaño de fragmento de la evaluación cambia con el contexto (sección 7). Con un solo entrenamiento no se puede separar una causa de otra.
   - **Medición y ruido:** el `val_loss` no se mide sobre un lote. `evaluate()` recorre el holdout completo, así que cada medición es determinista para un modelo dado. La variación aparece entre pasos, porque cada medición corresponde a un modelo distinto, y esta es una única ejecución sin réplicas. La dispersión de los controles (−0.0014 a −0.0108) y de las diferencias (−0.0045 a +0.0034) es comparable a los deltas que se quieren atribuir a los crecimientos. Estimar ese ruido requiere varias semillas.
2. **Brecha entrenamiento/validación.** En el guardado final (paso 33 400), la sonda de entrenamiento (`train_probe_loss_at_save`) es 3.424193 y la pérdida de validación en el holdout (`validation_loss_at_save`) es 3.504520: una diferencia de 0.080327, equivalente al 2,3 % de la sonda según la fórmula del código. Ambas cifras son evaluaciones completas, no lotes, aunque sobre textos distintos: la sonda está dentro de la muestra de entrenamiento y el holdout no se usó para entrenar. La sonda sigue la misma tendencia descendente que la validación en las cinco evaluaciones de la ventana (3.466348 → 3.424193, con un repunte en el paso 33 200 a 3.443628). No debe compararse con el `train_loss` por paso (3.2286 en el paso 33 600), que es de un solo lote.
3. **Mejoras marginales al final.** La mejora del macro score entre evaluaciones consecutivas fue de −0.001674, −0.001119, −0.001208 y −0.000309 (pasos 32 600 → 33 400). La última ventana mejora ~0.03 %, lo que sugiere un plateau con esta arquitectura. Este tramo es posterior al último crecimiento (paso 29 400).
4. **Presión de capacidad y gap de generalización.** Los cinco primeros crecimientos se dieron con presión de capacidad activa. Desde el paso 17 200 la presión desaparece y el gap de generalización (`val_loss` − sonda) / |sonda| es positivo: de +0.003006 a +0.013775 en el paso 27 800. Las ganancias de validación en plateau de los crecimientos posteriores bajan de 0.0036 a 0.0021 (pasos 17 200 a 27 800). Un gap positivo indica que la validación queda por encima de la sonda de entrenamiento; con estos datos no se puede separar si eso es sobreajuste o diferencia entre textos (la sonda y el holdout no son el mismo texto).
5. **Paciencia y estancamiento.** En el último registro `stale_evaluations` vale 1 y `total_evaluations` es 5. La parada automática usa `--early-stop-patience-evals`, que por defecto vale 30 (no se pasó en `comandos.txt`); con 1 evaluación sin mejora significativa no se activó. `STAGNATION_EVALS` (4) es el criterio para considerar un estancamiento antes de crecer, no para parar. Tampoco se activó el control de expansiones sin mejora (`--max-unproductive-growths`, 6 por defecto; `growth_trials_since_best` = 0). El JSON registra además `evaluations_since_growth` = 13, que es coherente con 8 (valor inicial del control nuevo, igual a `--post-growth-grace-evals`) más las 5 evaluaciones registradas, y que confirma el reinicio del control en el paso 32 400 (sección 5.1).

## 7. Limitaciones

- **Historial completo, sin recorte.** `etapaCFULL.growth_history.json` tiene 1 682 puntos de métricas, de los pasos 1 a 33 600. El límite de recorte del generador (2 000 puntos) no se alcanza. El punto del paso 32 401 es el primer registro de la reanudación (paso local 1). El último punto (paso 33 600) tiene `train_loss` pero `val_loss` null. El historial se guarda en cada registro (cada 20 pasos), mientras que `metrics.json` solo se escribe en evaluaciones y autoguardados; por eso el historial llega al paso 33 600 y `metrics.json` al 33 400. Las cifras de estado final de este informe usan el paso 33 400 de `metrics.json`; el valor del paso 33 600 aparece solo donde se indica (`train_loss`).
- **Final de la ejecución no registrado.** `metrics.json` no contiene las claves que el código escribe al terminar el bucle (`final_eval`, `early_stopped`, `steps_requested`) ni un guardado de interrupción manual. La ejecución, por tanto, no llegó al final normal, y el motivo de la interrupción no consta en los archivos. La última ejecución registra `steps_this_run` = 1 000 (paso 33 400 = 32 400 + 1 000).
- **Validación en el historial.** De los 1 682 puntos, 167 tienen `val_loss` (pasos 200 a 33 400, cada 200). En todas las entradas, `domain_losses` contiene solo el holdout; `data1_val.txt` aparece solo en las 5 evaluaciones de `cultivation_control.evaluation_history` (pasos 32 600–33 400).
- **Referencia inicial.** `initial_eval` y `baseline_eval` corresponden al paso 32 400 (inicio de la etapa 2), no al paso 0. Con los JSON no es posible calcular el macro score frente a una referencia del inicio del entrenamiento.
- **El protocolo de evaluación cambia con el contexto.** `evaluate()` trocea el holdout en fragmentos de la longitud del contexto vigente, así que un crecimiento de contexto cambia también la medición (hallazgo 1).
- **Datos.** Los JSON no registran el número de caracteres ni de tokens de `data1.txt` ni de `data1_val.txt`. Las dos etapas registran `data1.txt` desde carpetas distintas; con los archivos revisados no se puede comprobar que el contenido sea idéntico.
- **Vocabulario pequeño.** 1 024 tokens (256 bytes + merges) limitan la compresión y la granularidad del modelo.
- **Una sola ejecución.** No hay réplicas con otras semillas (`SEED = 42` en el código); la variabilidad de los resultados no está estimada.
- **Pérdida de entrenamiento por lote.** El `train_loss` por paso es de un lote (2 secuencias); los archivos no contienen un promedio por paso.
- **Discrepancia de pasos.** El comando pide 100 000 pasos; el último guardado es el paso 33 400 y el motivo de parada no consta (ver sección 1).

## 8. Conclusiones y trabajo futuro

**Conclusiones.**

- En el tramo 32 600–33 400 la pérdida de validación bajó en ambos dominios de forma consistente, y el macro score pasó de 0.998380 a 0.994070.
- A lo largo de todo el entrenamiento, el `train_loss` por paso bajó de 7.1554 (paso 1) a 3.2286 (paso 33 600), y el `val_loss` de 5.6712 (paso 200) a 3.5045 (paso 33 400), el mejor valor registrado. El 69.8 % de esa caída de validación ocurrió antes del primer crecimiento.
- **Hallazgo principal:** en los 9 crecimientos de anchura, profundidad y atención, el `val_loss` bajó entre 0.0029 y 0.0113 en los 200 pasos siguientes, pero el modelo sin crecer también bajaba entre 0.0014 y 0.0108 en ventanas equivalentes, así que estos datos no permiten atribuir la mejora al crecimiento; los 3 crecimientos de contexto subieron el `val_loss` entre 0.0860 y 0.1159 en los 200 pasos siguientes.
- La ganancia de validación en plateau por crecimiento se reduce con el tiempo: de 0.006–0.010 en los cinco primeros crecimientos a 0.002–0.004 en los siete últimos. El gap de generalización es positivo desde el paso 17 200.
- Con la arquitectura final (capacidad 96, profundidad 4, `d_model` 80, 5 cabezas, contexto 864), la última ventana de evaluación muestra una mejora de ~0.03 %, lo que sugiere que el modelo está cerca de un plateau con esta configuración.

**Trabajo futuro.**

- Ejecutar varias semillas y medir la variación del `val_loss` entre ellas en ventanas sin crecimiento, para tener la escala de ruido con la que comparar los efectos de cada crecimiento.
- Repetir la comparación de la tabla 5.4 con evaluación de longitud de fragmento fija, para separar el efecto del crecimiento de contexto del cambio de medición.
- Comprobar el efecto de inicializar a cero, en lugar de con la inicialización por defecto, las filas de posición nuevas tras un crecimiento de contexto.
- Evaluar con un corpus de validación más grande y documentar el número de caracteres y tokens de cada corpus.
- Promediar el `train_loss` sobre varios lotes por paso para obtener una brecha entrenamiento/validación más fiable.
- Registrar la referencia `initial_eval` en el paso 0 y mantener la misma `eval_signature` en todas las etapas, para que el control no se reinicie al reanudar.
- Aclarar el motivo por el que la ejecución no llegó al final normal después del paso 33 400.
- El experimento de escalado (comando "scale V1" de `comandos.txt`) es otro trabajo y queda fuera de este informe.

## 9. Reproducibilidad

**Archivos del núcleo y datos** (rutas relativas a la raíz del proyecto):

- `sovereign_growing_subword.py`: modelo, tokenizador BPE, reglas de crecimiento, control de cultivo y evaluación.
- `comandos.txt`: comandos del experimento (líneas 1–3).
- `datos/data1.txt` y `datos/data1_val.txt`: corpus de entrenamiento y validación.
- `checkpoints/etapaCFULL.metrics.json` y `checkpoints/etapaCFULL.growth_history.json`: métricas e historial de crecimiento usados en este informe.
- `checkpoints/etapaCFULL.pt`, `checkpoints/etapaCFULL.best.pt` y sus `.tokenizer.json`: checkpoints y tokenizador (no se cargaron para redactar este informe).
- `reporte/generar_graficas.py`: script que genera las figuras y el resumen de métricas.

**Regenerar las gráficas:**

```bat
python reporte/generar_graficas.py
```

El script lee `checkpoints/etapaCFULL.growth_history.json` y `checkpoints/etapaCFULL.metrics.json`, y genera las 3 figuras PNG a 150 dpi en `reporte/img/` (`fig1_loss_train_val.png`, `fig2_crecimiento_arquitectura.png`, `fig3_validacion_por_crecimiento.png`) y el resumen `reporte/img/resumen_metricas.md`, con los rangos, pérdidas, arquitectura, eventos, etapas y control de cultivo usados en este informe.
