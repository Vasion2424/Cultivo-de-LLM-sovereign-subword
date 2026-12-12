#!/usr/bin/env python3
"""Genera las gráficas y el resumen de métricas del experimento subword.

Solo lectura sobre checkpoints/. No carga archivos .pt ni entrena nada.

Uso (desde cualquier carpeta):
    python report/generar_graficas.py

Salida (en report/img/):
    fig1_loss_train_val.png
    fig2_crecimiento_arquitectura.png
    fig3_validacion_por_crecimiento.png
    resumen_metricas.md
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventana: solo escribe archivos
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
CHECKPOINTS = RAIZ / "checkpoints"
HISTORIAL_PATH = CHECKPOINTS / "etapaCFULL.growth_history.json"
METRICAS_PATH = CHECKPOINTS / "etapaCFULL.metrics.json"
SALIDA = Path(__file__).resolve().parent / "img"
DPI = 150
LIMITE_HISTORIAL = 2000  # el script de entrenamiento recorta el historial a 2000 puntos

NOMBRES_EVENTO = {
    "width": "anchura",
    "depth": "profundidad",
    "attention": "atención",
    "context": "contexto",
}


# ---------------------------------------------------------------- utilidades
def cargar_json(ruta):
    """Lee un JSON; si falta, avisa y devuelve un diccionario vacío."""
    if not ruta.exists():
        print(f"[AVISO] No existe {ruta.relative_to(RAIZ)}; se omiten sus datos.")
        return {}
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def suavizar(valores, alpha=0.1):
    """Media móvil exponencial (EMA)."""
    salida, acumulado = [], None
    for v in valores:
        acumulado = v if acumulado is None else alpha * v + (1 - alpha) * acumulado
        salida.append(acumulado)
    return salida


def etiqueta_dominio(nombre):
    """'ruta\\\\data1.txt [holdout 5%]' -> 'data1.txt [holdout 5%]'."""
    m = re.match(r"^(.*?)(\s*\[.*\])?$", nombre)
    ruta, sufijo = m.group(1), (m.group(2) or "")
    base = re.split(r"[\\/]", ruta)[-1]
    return base + sufijo


def clave_primaria(evaluacion):
    """Devuelve el dominio holdout (el que usa el script para el checkpoint)."""
    for k in evaluacion:
        if "holdout" in k:
            return k
    return next(iter(evaluacion), None)


def sin_datos(ax, texto="Sin datos en el JSON"):
    ax.text(0.5, 0.5, texto, ha="center", va="center", transform=ax.transAxes, color="gray")
    ax.set_xticks([])
    ax.set_yticks([])


def marcar_eventos(ax, eventos, etapas, con_etiqueta=False):
    """Líneas verticales en cada evento de crecimiento y en cada cambio de etapa."""
    for e in eventos:
        ax.axvline(e["step"], color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        if con_etiqueta:
            tipo = NOMBRES_EVENTO.get(e.get("type"), e.get("type", ""))
            ax.text(e["step"], 0.98, f" {tipo}", rotation=90, va="top", ha="right",
                    transform=ax.get_xaxis_transform(), fontsize=7, color="dimgray")
    for i, et in enumerate(etapas[1:], start=2):
        ax.axvline(et["start_step"], color="red", linestyle="-", linewidth=1.2, alpha=0.8)
        if con_etiqueta:
            ax.text(et["start_step"], 0.02, f" etapa {i}", rotation=90, va="bottom", ha="right",
                    transform=ax.get_xaxis_transform(), fontsize=8, color="red")


def _limpiar_ejes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.3)


# ---------------------------------------------------------------- figuras
def figura_perdida(metricas, eventos, etapas):
    fig, ax = plt.subplots(figsize=(10, 5.8))
    _limpiar_ejes(ax)
    if not metricas:
        sin_datos(ax)
    else:
        pasos = [m["step"] for m in metricas]
        train = [m["train_loss"] for m in metricas]
        ax.plot(pasos, train, color="#9ecae1", linewidth=0.6, alpha=0.7,
                label="train_loss (cruda)")
        ax.plot(pasos, suavizar(train), color="#1f77b4", linewidth=2.0,
                label="train_loss (suavizada, EMA α=0.1)")
        val = [(m["step"], m["val_loss"]) for m in metricas if m.get("val_loss") is not None]
        if val:
            ax.scatter([p for p, _ in val], [v for _, v in val], s=12, color="#d62728",
                       zorder=3, label="val_loss (holdout, cada 200 pasos)")
        marcar_eventos(ax, eventos, etapas, con_etiqueta=True)
        ax.set_xlabel("Paso de entrenamiento")
        ax.set_ylabel("Pérdida (cross-entropy)")
    ax.set_title("Pérdida de entrenamiento y validación\n"
                 "Líneas grises: eventos de crecimiento · roja: inicio de etapa",
                 fontsize=11, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig1_loss_train_val.png", dpi=DPI)
    plt.close(fig)


def figura_arquitectura(metricas, eventos, etapas):
    campos = [
        ("capacity", "Capacidad (anchura de neuronas)"),
        ("depth", "Profundidad (número de capas)"),
        ("d_model", "d_model (dimensión del modelo)"),
        ("heads", "Cabezas de atención"),
        ("context", "Contexto (tokens)"),
    ]
    fig, ejes = plt.subplots(len(campos), 1, figsize=(10, 12), sharex=True)
    for ax, (campo, titulo) in zip(ejes, campos):
        _limpiar_ejes(ax)
        pares = [(m["step"], m["architecture"].get(campo))
                 for m in metricas if m.get("architecture", {}).get(campo) is not None]
        if not pares:
            sin_datos(ax)
        else:
            ax.step([p for p, _ in pares], [v for _, v in pares], where="post",
                    color="#2ca02c", linewidth=1.8)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            marcar_eventos(ax, eventos, etapas)
        ax.set_title(titulo, fontsize=10, loc="left")
        ax.set_ylabel(campo, fontsize=9)
    ejes[-1].set_xlabel("Paso de entrenamiento")
    fig.suptitle("Crecimiento de la arquitectura durante el entrenamiento\n"
                 "Líneas grises: eventos de crecimiento · roja: inicio de etapa",
                 fontsize=12, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(SALIDA / "fig2_crecimiento_arquitectura.png", dpi=DPI)
    plt.close(fig)


def figura_validacion(ctrl, metricas_json):
    hist_val = ctrl.get("growth_validation_history", []) or []
    hist_tr = ctrl.get("growth_train_history", []) or []
    evals = ctrl.get("evaluation_history", []) or []
    n = min(len(hist_val), len(hist_tr)) if (hist_val and hist_tr) else max(len(hist_val), len(hist_tr))
    hist_val, hist_tr = hist_val[-n:] if n else [], hist_tr[-n:] if n else []
    if len(evals) >= n and n:
        pasos = [e.get("global_step", i + 1) for i, e in enumerate(evals[-n:])]
    else:
        pasos = list(range(1, n + 1))

    fig = plt.figure(figsize=(10, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])
    for ax in (ax1, ax2, ax3):
        _limpiar_ejes(ax)

    if n:
        ax1.plot(pasos, hist_val, marker="o", color="#1f77b4")
        ax1.axhline(1.0, color="gray", linestyle=":", linewidth=1, label="línea base (1.0)")
        ax1.legend(fontsize=8, frameon=False)
        ax1.set_title("Puntuación macro de validación\n(cociente vs. línea base; menor = mejor)",
                      fontsize=10, loc="left")
        ax1.set_xlabel("Paso de la evaluación")
        ax1.set_ylabel("Puntuación")

        ax2.plot(pasos, hist_tr, marker="o", color="#ff7f0e")
        ax2.set_title("Pérdida de entrenamiento (sonda)\npor evaluación de crecimiento",
                      fontsize=10, loc="left")
        ax2.set_xlabel("Paso de la evaluación")
        ax2.set_ylabel("Pérdida")
        for ax in (ax1, ax2):
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    else:
        sin_datos(ax1)
        sin_datos(ax2)

    inicial = metricas_json.get("initial_eval", {}) or {}
    actual = metricas_json.get("current_eval", {}) or {}
    dominios = list(inicial.keys())
    if dominios:
        x = list(range(len(dominios)))
        ancho = 0.38
        vi = [inicial[d] for d in dominios]
        va = [actual.get(d, float("nan")) for d in dominios]
        b1 = ax3.bar([i - ancho / 2 for i in x], vi, ancho, color="#bdbdbd", label="inicial")
        b2 = ax3.bar([i + ancho / 2 for i in x], va, ancho, color="#1f77b4", label="final (current)")
        for barras in (b1, b2):
            for b in barras:
                if b.get_height() == b.get_height():  # descarta NaN
                    ax3.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.4f}",
                             ha="center", va="bottom", fontsize=8)
        ax3.set_xticks(x)
        ax3.set_xticklabels([etiqueta_dominio(d) for d in dominios], fontsize=9)
        valores = [v for v in vi + va if v == v]
        if valores:
            ax3.set_ylim(min(valores) - 0.03, max(valores) + 0.02)
        ax3.legend(fontsize=8, frameon=False, loc="upper right")
        ax3.set_title("Pérdida de validación por dominio: inicial vs. final\n"
                      "(el eje Y no empieza en cero; diferencias pequeñas)", fontsize=10, loc="left")
        ax3.set_ylabel("Pérdida de validación")
    else:
        sin_datos(ax3)

    fig.suptitle("Validación por evaluación de crecimiento", fontsize=12, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(SALIDA / "fig3_validacion_por_crecimiento.png", dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- resumen
def f4(x):
    return "n/d" if x is None else f"{x:.4f}"


def arq_texto(a):
    if not a:
        return "n/d"
    return (f"capacidad={a.get('capacity')}, profundidad={a.get('depth')}, "
            f"d_model={a.get('d_model')}, cabezas={a.get('heads')}, "
            f"contexto={a.get('context')}, vocab={a.get('vocab_size')}")


def escribir_resumen(historial, metricas_json):
    metricas = historial.get("metrics", []) or []
    eventos = historial.get("events", []) or []
    etapas = historial.get("stages", []) or []
    ctrl = metricas_json.get("cultivation_control", {}) or {}
    init_eval = metricas_json.get("initial_eval", {}) or {}
    cur_eval = metricas_json.get("current_eval", {}) or {}

    L = []
    L.append("# Resumen de métricas · experimento subword (etapaCFULL)")
    L.append("")
    L.append("Generado por `report/generar_graficas.py` a partir de "
             "`checkpoints/etapaCFULL.growth_history.json` y `checkpoints/etapaCFULL.metrics.json`. "
             "Todas las cifras provienen de esos JSON.")
    L.append("")

    # Rango de steps
    L.append("## Rango de datos")
    if metricas:
        pasos = [m["step"] for m in metricas]
        L.append(f"- Puntos de métricas en el historial: {len(metricas)}")
        L.append(f"- Rango de steps: {min(pasos)} a {max(pasos)}")
        recortado = len(metricas) >= LIMITE_HISTORIAL
        L.append("- Recorte a 2000 puntos: "
                 + ("**sí**, el historial puede no contener el inicio del entrenamiento."
                    if recortado else f"no (hay {len(metricas)} puntos, menos de 2000; el historial conserva el inicio)."))
    else:
        L.append("- Sin datos de métricas.")
    n_val = sum(1 for m in metricas if m.get("val_loss") is not None)
    L.append(f"- Puntos con validación (`val_loss`): {n_val}")
    L.append(f"- Eventos de crecimiento registrados: {len(eventos)}")
    L.append(f"- Etapas registradas: {len(etapas)}")
    if metricas and metricas_json.get("global_step") is not None:
        ult = max(pasos)
        if ult != metricas_json["global_step"]:
            L.append(f"- Nota: el último punto del historial es el paso {ult}, mientras que "
                     f"`metrics.json` indica `global_step` = {metricas_json['global_step']}. "
                     "Posiblemente el historial se guardó después del último `metrics.json` "
                     "(sus fechas de modificación difieren).")
    L.append("")

    # Pérdidas
    L.append("## Pérdidas")
    if metricas:
        tr = [m["train_loss"] for m in metricas]
        vals = [(m["step"], m["val_loss"]) for m in metricas if m.get("val_loss") is not None]
        L.append(f"- train_loss inicial (paso {metricas[0]['step']}): {f4(tr[0])}")
        L.append(f"- train_loss final (paso {metricas[-1]['step']}): {f4(tr[-1])}")
        L.append(f"- train_loss mínimo puntual: {f4(min(tr))} (valor de un solo lote; ruidoso)")
        if vals:
            mejor_paso, mejor_val = min(vals, key=lambda t: t[1])
            L.append(f"- val_loss inicial (primer punto de validación, paso {vals[0][0]}): {f4(vals[0][1])}")
            L.append(f"- val_loss final (paso {vals[-1][0]}): {f4(vals[-1][1])}")
            L.append(f"- **Mejor val_loss**: {f4(mejor_val)} en el paso {mejor_paso}")
    if init_eval:
        k = clave_primaria(init_eval)
        L.append("")
        L.append("Evaluación inicial y final (`metrics.json`):")
        L.append("")
        L.append("| Dominio | Inicial | Final (current) | Diferencia |")
        L.append("|---|---|---|---|")
        for d in init_eval:
            i0, i1 = init_eval[d], cur_eval.get(d)
            dif = "n/d" if i1 is None else f"{i1 - i0:+.4f}"
            L.append(f"| {etiqueta_dominio(d)} | {f4(i0)} | {f4(i1)} | {dif} |")
        L.append("")
        L.append(f"- Dominio primario de validación: `{etiqueta_dominio(k)}`")
    if "macro_validation_score" in metricas_json:
        L.append(f"- Puntuación macro de validación final: {f4(metricas_json['macro_validation_score'])} "
                 f"(menor que 1.0 indica mejora frente a la línea base)")
    if ctrl.get("best_macro_score") is not None:
        L.append(f"- Mejor puntuación macro registrada: {f4(ctrl['best_macro_score'])} "
                 f"en el paso {ctrl.get('best_step')}")
    if metricas_json.get("train_probe_loss_at_save") is not None:
        L.append(f"- train_loss (sonda) al guardar: {f4(metricas_json['train_probe_loss_at_save'])}")
    L.append("")

    # Arquitectura
    L.append("## Arquitectura")
    arq_ini = metricas[0].get("architecture") if metricas else None
    arq_fin = metricas[-1].get("architecture") if metricas else None
    if arq_ini is None and etapas:
        arq_ini = etapas[0].get("start_architecture")
    L.append(f"- Inicial (paso {metricas[0]['step'] if metricas else 'n/d'}): {arq_texto(arq_ini)}")
    L.append(f"- Final (paso {metricas[-1]['step'] if metricas else 'n/d'}): {arq_texto(arq_fin)}")
    L.append("")

    # Eventos
    L.append("## Eventos de crecimiento")
    if eventos:
        L.append("")
        L.append("| # | Paso | Tipo | Cambio |")
        L.append("|---|---|---|---|")
        for i, e in enumerate(eventos, 1):
            old, new = e.get("old_architecture", {}), e.get("new_architecture", {})
            campos = ["capacity", "depth", "d_model", "heads", "context"]
            cambios = [f"{c}: {old.get(c)}→{new.get(c)}" for c in campos if old.get(c) != new.get(c)]
            L.append(f"| {i} | {e.get('step')} | {NOMBRES_EVENTO.get(e.get('type'), e.get('type'))} | "
                     f"{', '.join(cambios) or 'sin cambio visible'} |")
    else:
        L.append("- Sin eventos de crecimiento registrados.")
    diag = (metricas_json.get("diagnosis", {}) or {}).get("growth_events")
    if diag is not None and len(diag) != len(eventos):
        L.append(f"- Nota: `diagnosis.growth_events` tiene {len(diag)} eventos y el historial {len(eventos)}.")
    L.append("")

    # Etapas
    L.append("## Etapas")
    if etapas:
        for i, et in enumerate(etapas, 1):
            L.append(f"- Etapa {i}: inicio en paso {et.get('start_step')}, "
                     f"fecha de inicio {et.get('started_at')}, etiqueta de corpus `{et.get('label')}`, "
                     f"replay: {et.get('replay_label')}")
        L.append("- Nota: ambas etapas usan la etiqueta de corpus `data1`; cambia la ruta del archivo de datos "
                 "entre etapas (las rutas no se transcriben aquí).")
    else:
        L.append("- Sin etapas registradas.")
    L.append("")

    # Control
    L.append("## Control de cultivo")
    if ctrl:
        L.append(f"- Evaluaciones totales: {ctrl.get('total_evaluations')}")
        L.append(f"- Paso del mejor checkpoint: {ctrl.get('best_step')}")
        L.append(f"- Motivo de parada: {ctrl.get('stop_reason') or 'ninguno registrado (ejecución completa)'}")
    L.append("")

    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "resumen_metricas.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- main
def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    historial = cargar_json(HISTORIAL_PATH)
    metricas_json = cargar_json(METRICAS_PATH)

    metricas = historial.get("metrics", []) or []
    eventos = historial.get("events", []) or []
    etapas = historial.get("stages", []) or []
    ctrl = metricas_json.get("cultivation_control", {}) or {}

    figura_perdida(metricas, eventos, etapas)
    figura_arquitectura(metricas, eventos, etapas)
    figura_validacion(ctrl, metricas_json)
    escribir_resumen(historial, metricas_json)

    for nombre in ("fig1_loss_train_val.png", "fig2_crecimiento_arquitectura.png",
                   "fig3_validacion_por_crecimiento.png", "resumen_metricas.md"):
        ruta = SALIDA / nombre
        print(f"[OK] {ruta.relative_to(RAIZ)} ({ruta.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
