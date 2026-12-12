# Resumen de métricas · experimento subword (etapaCFULL)

Generado por `report/generar_graficas.py` a partir de `checkpoints/etapaCFULL.growth_history.json` y `checkpoints/etapaCFULL.metrics.json`. Todas las cifras provienen de esos JSON.

## Rango de datos
- Puntos de métricas en el historial: 1682
- Rango de steps: 1 a 33600
- Recorte a 2000 puntos: no (hay 1682 puntos, menos de 2000; el historial conserva el inicio).
- Puntos con validación (`val_loss`): 167
- Eventos de crecimiento registrados: 12
- Etapas registradas: 2
- Nota: el último punto del historial es el paso 33600, mientras que `metrics.json` indica `global_step` = 33400. Posiblemente el historial se guardó después del último `metrics.json` (sus fechas de modificación difieren).

## Pérdidas
- train_loss inicial (paso 1): 7.1554
- train_loss final (paso 33600): 3.2286
- train_loss mínimo puntual: 3.1710 (valor de un solo lote; ruidoso)
- val_loss inicial (primer punto de validación, paso 200): 5.6712
- val_loss final (paso 33400): 3.5045
- **Mejor val_loss**: 3.5045 en el paso 33400

Evaluación inicial y final (`metrics.json`):

| Dominio | Inicial | Final (current) | Diferencia |
|---|---|---|---|
| data1.txt [holdout 5%] | 3.5237 | 3.5045 | -0.0192 |
| data1_val.txt | 3.5672 | 3.5443 | -0.0229 |

- Dominio primario de validación: `data1.txt [holdout 5%]`
- Puntuación macro de validación final: 0.9941 (menor que 1.0 indica mejora frente a la línea base)
- Mejor puntuación macro registrada: 0.9941 en el paso 33400
- train_loss (sonda) al guardar: 3.4242

## Arquitectura
- Inicial (paso 1): capacidad=32, profundidad=1, d_model=32, cabezas=2, contexto=256, vocab=1024
- Final (paso 33600): capacidad=96, profundidad=4, d_model=80, cabezas=5, contexto=864, vocab=1024

## Eventos de crecimiento

| # | Paso | Tipo | Cambio |
|---|---|---|---|
| 1 | 5400 | anchura | capacity: 32→48 |
| 2 | 7000 | profundidad | depth: 1→2 |
| 3 | 8600 | atención | d_model: 32→48, heads: 2→3 |
| 4 | 10800 | contexto | context: 256→384 |
| 5 | 12600 | anchura | capacity: 48→64 |
| 6 | 17200 | profundidad | depth: 2→3 |
| 7 | 19000 | atención | d_model: 48→64, heads: 3→4 |
| 8 | 20600 | contexto | context: 384→576 |
| 9 | 24400 | anchura | capacity: 64→96 |
| 10 | 26000 | profundidad | depth: 3→4 |
| 11 | 27800 | atención | d_model: 64→80, heads: 4→5 |
| 12 | 29400 | contexto | context: 576→864 |

## Etapas
- Etapa 1: inicio en paso 0, fecha de inicio 2026-10-18 01:13:03, etiqueta de corpus `data1`, replay: ninguno
- Etapa 2: inicio en paso 32400, fecha de inicio 2026-11-29 11:03:02, etiqueta de corpus `data1`, replay: ninguno
- Nota: ambas etapas usan la etiqueta de corpus `data1`; cambia la ruta del archivo de datos entre etapas (las rutas no se transcriben aquí).

## Control de cultivo
- Evaluaciones totales: 5
- Paso del mejor checkpoint: 33400
- Motivo de parada: ninguno registrado (ejecución completa)
