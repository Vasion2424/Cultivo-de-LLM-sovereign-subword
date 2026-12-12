# Cultivo-de-LLM-sovereign-subword

A small language model that **grows during training** ("cultivo"): its capacity (FFN width), depth (number of blocks), `d_model`, attention heads and context length are increased step by step as training progresses. It uses a **subword BPE tokenizer with 1,024 tokens** over UTF-8 bytes.

This repository is the successor of [Cultivo-de-LLM](https://github.com/Vasion2424/Cultivo-de-LLM) (byte-level, by vasion2424). It is a self-contained, reproducible snapshot of the experiment: core code, corpus, checkpoints, metrics, report and figures.

> **Status: training is not finished.** The model is still small and its outputs are still often incoherent. The author has decided to close training with the current data (see [Training closed](#8-training-closed)), so this repository documents the state at checkpoint step 33,400.

---

## 1. Description

- **What it is:** a small causal language model (`MiniLM`) with token and position embeddings, Transformer blocks with multi-head attention, and a sparse feed-forward network (`SovereignFFN`) whose nodes are created and pruned by usage rules (`SovereignRules`).
- **What grows:** four growth types are recorded in the history: `width` (FFN capacity), `depth` (adds a block), `attention` (`d_model` and/or heads) and `context` (maximum context length). Growth events alternate in a rotating order and are triggered by capacity pressure or by a validation plateau.
- **Tokenizer:** byte-level BPE (`ByteLevelBPETokenizer`), with no external dependencies. IDs 0–255 are the UTF-8 bytes; merges are learned up to a vocabulary of 1,024. The tokenizer is saved next to the checkpoint.
- **Single script:** `sovereign_growing_subword.py` contains the model, the tokenizer, the growth rules, the cultivation control, evaluation, training, resume and chat.

## 2. Status

| Item | Value |
|---|---|
| Parameters | 463,072 |
| `d_model` | 80 (grown from 32) |
| Blocks (depth) | 4 (grown from 1) |
| Attention heads | 5 (grown from 2) |
| FFN capacity (nodes) | 96 (grown from 32) |
| Context length | 864 tokens (grown from 256) |
| Vocabulary (BPE) | 1,024 |
| Final checkpoint | step 33,400 (`checkpoints/etapaCFULL.pt`) |
| Best checkpoint file | step 33,200 (`checkpoints/etapaCFULL.best.pt`) |
| Holdout loss (`data1.txt`, 5 %) | 3.5045 nats/token |
| Validation loss (`data/data1_val.txt`) | 3.5443 nats/token |
| Macro validation score | 0.99407 (lower is better; relative to the reference at step 32,400) |
| Growth events | 12, between steps 5,400 and 29,400 |

Notes on these numbers:

- The **best** checkpoint file holds step 33,200 (macro score 0.994379). The score at step 33,400 (0.994070) improved by 0.000309, which is below the `--min-improvement` threshold of 0.001, so `etapaCFULL.best.pt` was not replaced. This is the code's behaviour, not a contradiction.
- The reference for the macro score is step 32,400 (start of the second training stage), not step 0. See [section 7](#7-brief-loss-of-training-steps-and-recovery).
- Losses are cross-entropy in **nats per BPE token**. They are not directly comparable to bits per byte (see section 4).

## 3. Figures

![Training and validation loss](report/img/fig1_loss_train_val.png)

*Figure 1. Training loss per step (one batch, light blue), its EMA-smoothed curve (dark blue), and validation loss on the holdout every 200 steps (red). Grey dashed lines mark the 12 growth events; the red line marks the start of stage 2 (step 32,400). Validation rises at the three context-growth events (steps 10,800, 20,600 and 29,400).*

![Architecture growth](report/img/fig2_crecimiento_arquitectura.png)

*Figure 2. Architecture over training: capacity 32 → 48 → 64 → 96, depth 1 → 2 → 3 → 4, `d_model` 32 → 48 → 64 → 80, heads 2 → 3 → 4 → 5, context 256 → 384 → 576 → 864.*

![Validation per growth evaluation](report/img/fig3_validacion_por_crecimiento.png)

*Figure 3. Macro validation score (left, below the 1.0 line is better) and training probe (right) over the five evaluations between steps 32,600 and 33,400, plus initial vs. final per-domain validation loss (bottom).*

## 4. Comparison with Cultivo-de-LLM (byte)

Summary taken from the project comparison notes. The base project is [Cultivo-de-LLM](https://github.com/Vasion2424/Cultivo-de-LLM) (byte-level tokenizer, 256 symbols).

| Field | Cultivo-de-LLM (byte) | Cultivo-de-LLM-sovereign-subword (this repo) |
|---|---|---|
| Tokenization | Bytes (256 symbols) | BPE over bytes (1,024 tokens) |
| `d_model` | 32 → 64 | 32 → 80 |
| Blocks | 1 → 3 | 1 → 4 |
| Attention heads | 2 → 4 | 2 → 5 |
| Context | 256 → 576 | 256 → 864 |
| Final loss | 2.492 nats/byte (= 3.595 bits/byte), 5 % holdout of its own corpus | 3.5045 nats/token on holdout; **2.613 bits/byte** after normalization |
| Macro score | 0.4375 (as stated in the base README) | 0.99407 (own metric) |
| Total training steps | Not published | 33,400 |
| Parameters | Not published | 463,072 |
| License | MIT | MIT |

**Normalization (INDICATIVE only).** The two losses use different units. The base project's code computes nats per byte; this repository reports nats per token. To put both in bits per byte:

- bits/byte = nats/token ÷ (ln 2 × bytes/token)
- This repository: 3.54429 nats/token on `data/data1_val.txt`, which has 1.9568 bytes per token → **2.613 bits/byte**.
- Base: 2.492 nats/byte = **3.595 bits/byte**.
- Difference: about **0.98 bits/byte lower (~27 %)**.

This comparison is **indicative, not conclusive**. The corpora and holdouts are different (the base uses its own 5 % holdout; this repository uses `data/data1_val.txt`), the tokenizers are different, and the macro scores are each repository's own metric. It does not establish which model is better.

**Index of related repositories (vasion2424):**

- Author profile: https://github.com/vasion2424
- Cultivo-de-LLM (byte-level base): https://github.com/Vasion2424/Cultivo-de-LLM
- Cultivo-de-LLM README: https://github.com/Vasion2424/Cultivo-de-LLM/blob/main/README.md
- sovereign: https://github.com/Vasion2424/sovereign
- sovereign-drone-3d: https://github.com/Vasion2424/sovereign-drone-3d

## 5. Quality

In the author's hands-on use the model already interprets prompts noticeably better than the earlier byte-level Cultivo-de-LLM. The normalized loss above is consistent with that impression, but it is a single indicative metric, not a benchmark.

The outputs are still **not coherent in many cases**. This is the real output of the chat mode, with the prompt `Hola, que es una planta?`, sampling at temperature 0.8, top-k 40 and 60 new tokens (one run, from `--chat`):

```
Cultivo subword: ...etapaCFULL.pt
Bloques: 4; FFN: 96; d_model: 80
Contexto: 864 tokens | vocabulario BPE: 1024
Consola de inferencia: no modifica los pesos.
Tú: Modelo:  ¿Podrenta Mio ¿Qui seguno el los ¿Qué ¿Qué conmo la de los de y una en si en su estras?
```

The output has some Spanish-like words but does not form meaningful sentences. A proper quality assessment would need many prompts and saved outputs, which have not been produced yet. **Much more training is still needed.**

## 6. Limitations

- **Training is not finished.** The model is still small and needs considerably more training.
- **Growth is not shown to improve validation loss by itself.** In the report's analysis, validation dropped after width, depth and attention growths, but the same drop happened in windows without growth, so the data cannot attribute the gain to growth. Context growths raised validation loss clearly (about +0.09 to +0.12 in the 200 steps after each event). Only one training run exists; no variance across seeds has been measured.
- **No seed flag.** There is no command-line option for the random seed; `SEED = 42` is fixed in `sovereign_growing_subword.py`.
- **Slow on CPU with the full corpus.** BPE tokenization is written in pure Python, so reproducing training on the full `data/data1.txt` is very slow before step 1 on CPU.
- **Unsafe checkpoint loading.** `torch.load` is called with `weights_only=False`, which can execute arbitrary code from a pickle. Only load checkpoints you trust.
- **Visual panel.** Training and resume open a visual panel on port **8765**. Use `--no-visual` to disable it.

## 7. Brief loss of training steps and recovery

- When training was resumed at **step 32,400**, the cultivation control was reset: the evaluation signature changed between the two stages (the paths of the data files differ), and the code restarts the control when that signature does not match. The reference point of the report's comparisons is therefore step 32,400, not step 0.
- The training history records steps up to **33,600**, but the **last saved checkpoint is step 33,400**. Steps 33,401 to 33,600 were never saved, and they are discarded: **all figures in this README correspond to checkpoint 33,400**.
- The author reports that training was recovered from previously saved data (checkpoints, `.bak` autosaves and metrics) after this brief loss. The files in this repository do not log that recovery: the code has a backup-loading mechanism, but no record of its use, and the `.bak` files are not part of this repository. No further detail is claimed here.

## 8. Training closed

By decision of the author, training is **closed with the current data**. No more compute will be spent on it, because the improvement is considered demonstrated with these data. The limitations in section 6 still apply; in particular, the attribution of the gain to growth itself is not established.

## 9. Reproducibility

### Repository structure

```
Cultivo-de-LLM-sovereign-subword/
├── sovereign_growing_subword.py          # core: model, BPE, growth rules, control, train, resume, chat
├── requirements.txt
├── LICENSE
├── .gitignore
├── data/
│   ├── data1.txt                         # training corpus (95 % used for training, last 5 % as holdout)
│   └── data1_val.txt                     # validation corpus
├── checkpoints/
│   ├── etapaCFULL.pt                     # final checkpoint, step 33,400
│   ├── etapaCFULL.best.pt                # best checkpoint file, step 33,200
│   ├── etapaCFULL.pt.tokenizer.json
│   ├── etapaCFULL.best.pt.tokenizer.json
│   ├── etapaCFULL.metrics.json
│   └── etapaCFULL.growth_history.json
├── report/
│   ├── INFORME_experimento_subword.md    # full report
│   ├── generar_graficas.py               # regenerates figures and summary
│   └── img/
│       ├── fig1_loss_train_val.png
│       ├── fig2_crecimiento_arquitectura.png
│       ├── fig3_validacion_por_crecimiento.png
│       └── resumen_metricas.md           # metrics summary (generated)
├── reproduce/
│   ├── train.ps1 / train.sh              # training from scratch
│   ├── resume.ps1 / resume.sh            # resume from a checkpoint
│   └── chat.ps1 / chat.sh                # interactive chat
├── assets/
│   └── logo.png
└── README.md
```

Note: the report and its summary use the original folder names `reporte/` and `datos/`; in this repository they are `report/` and `data/`.

### Environment

- Tested with **Python 3.13.3** and **torch 2.7.1+cpu** (CPU only). The only real requirement is `torch>=2.7`; the code was tested with 2.7.1.
- `requirements.txt` declares `torch>=2.7` and `matplotlib` (matplotlib is needed only for `report/generar_graficas.py`).

```bash
pip install -r requirements.txt
```

All commands below are run from the repository root with relative paths.

### Chat with the checkpoint (does not modify the weights)

```bash
python sovereign_growing_subword.py --chat --checkpoint checkpoints/etapaCFULL.pt
```

Windows helpers: `reproduce/chat.ps1`; Linux/macOS: `bash reproduce/chat.sh`. To use another checkpoint, set `CULTIVO_CKPT`.

### Train from scratch (long run)

```bash
python sovereign_growing_subword.py --dataset data/data1.txt --steps 100000 --out checkpoints/etapaCFULL.desde_cero.pt --autosave-interval 1000 --eval-dataset data/data1_val.txt
```

Helpers: `reproduce/train.ps1` or `bash reproduce/train.sh`. **Warning:** the output goes to `--out`. The helper scripts write by default to `checkpoints/etapaCFULL.desde_cero.pt`, so the released checkpoint `checkpoints/etapaCFULL.pt` is not overwritten. To use another output path, set `CULTIVO_CKPT`. 100,000 steps is a long run, and on CPU the full corpus is slow to tokenize (see section 6).

### Resume training

```bash
python sovereign_growing_subword.py --dataset data/data1.txt --steps 100000 --checkpoint checkpoints/etapaCFULL.pt --out checkpoints/etapaCFULL.resumed.pt --autosave-interval 1000 --eval-dataset data/data1_val.txt
```

Helpers: `reproduce/resume.ps1` or `bash reproduce/resume.sh`. They write to `checkpoints/etapaCFULL.resumed.pt` by default and never overwrite the input checkpoint; you can change the output with `CULTIVO_OUT`.

**Warning:** passing the same path to `--checkpoint` and `--out` overwrites the checkpoint (and creates a `.bak` backup). Do not do that on this repository. Training is closed (section 8), so resuming is only needed to continue the experiment.

### Regenerate the figures and summary

```bash
python report/generar_graficas.py
```

This reads `checkpoints/etapaCFULL.growth_history.json` and `checkpoints/etapaCFULL.metrics.json` (read only; it loads no `.pt` file) and writes the three PNG figures at 150 dpi and `report/img/resumen_metricas.md` into `report/img/`.

## 10. Next research: universal sovereign coupler

The next line of research is a **universal and sovereign coupler (acoplador universal y soberano)**: a coupling that is portable to any **open-weight fixed model**, built on this growth system. The first step is exploring growth and configuration of open-weight fixed models. No results of this stage exist yet.

## 11. New private laboratory

A small **private, self-financed laboratory** is being set up to carry out the sovereign coupling project and to publish the following experiments and advances.

How this repository serves as the base for future research: it fixes the baseline that later work can be compared against. It contains the core code, the checkpoints, the metrics, and a reproducible procedure (commands, figure generation, and an honest status section). Future experiments should follow the same pattern: code, data, checkpoints and metrics kept in the repository, figures generated by script, and a README that states what has been shown and what has not.

## 12. License

MIT License, Copyright (c) 2026 vasion2424. See [LICENSE](LICENSE).

---

## Resumen en español

**Cultivo-de-LLM-sovereign-subword** es un modelo de lenguaje pequeño que crece durante el entrenamiento (anchura de la FFN, profundidad, `d_model`, cabezas de atención y contexto) y usa un tokenizador BPE de subpalabras de 1.024 tokens sobre bytes UTF-8. Es el sucesor de [Cultivo-de-LLM](https://github.com/Vasion2424/Cultivo-de-LLM), que era a nivel de byte.

**Estado:** 463,072 parámetros; `d_model` 80, 4 bloques, 5 cabezas, FFN 96 y contexto 864. El checkpoint final es el paso 33,400 (el archivo *best* corresponde al paso 33,200). Pérdida en el holdout de 3.5045 y en `data/data1_val.txt` de 3.5443 nats/token; macro score 0.99407. Hubo 12 eventos de crecimiento entre los pasos 5,400 y 29,400.

**Comparativa (indicativa):** normalizada a bits por byte, el proyecto actual da 2.613 frente a 3.595 del Cultivo-de-LLM de byte (unos 27 % menos). Los corpus y los holdouts son distintos, así que no demuestra qué modelo es mejor.

**Calidad:** según el autor, el modelo ya interpreta los *prompts* notablemente mejor que el Cultivo-de-LLM de byte. Aun así, las salidas siguen siendo poco coherentes en muchos casos, y falta bastante entrenamiento.

**Limitaciones:** falta entrenamiento; el crecimiento por sí solo no se demostró como causa de la mejora de la validación; no hay opción de semilla (`SEED = 42` fijo); con CPU, la tokenización BPE en Python puro hace lenta la reproducción con el corpus completo; `torch.load` usa `weights_only=False`, así que solo se deben cargar checkpoints de confianza; el panel visual usa el puerto 8765 salvo con `--no-visual`.

**Incidencia:** la reanudación desde el paso 32,400 reinició el control de cultivo. El historial llega al paso 33,600, pero el último checkpoint guardado es el 33,400; los pasos 33,401–33,600 se descartan y todas las cifras corresponden al checkpoint 33,400. El autor indica que se recuperó desde datos guardados anteriormente; los archivos del repositorio no registran esa recuperación.

**Cierre:** por decisión del autor, el entrenamiento se da por cerrado con los datos actuales, sin más cómputo.

**Siguiente investigación:** un acoplador universal y soberano, portable a modelos fijos de pesos abiertos, empezando por explorar el crecimiento y la configuración de esos modelos. Se está construyendo un laboratorio privado y autofinanciado para este proyecto y para publicar los siguientes experimentos.

<p align="center"><img src="assets/logo.png" alt="Lab logo" width="240"></p>
