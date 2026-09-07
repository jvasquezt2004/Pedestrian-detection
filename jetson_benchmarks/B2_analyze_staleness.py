#!/usr/bin/env python3
"""
B2 - Obsolescencia (staleness) del mapa de profundidad.
Bloque B / Protocolo experimental IEEE-ESL-Jun-26-0482

Como Lite-Mono corre cada N frames, la profundidad asociada a un
obstáculo en movimiento puede estar desactualizada. Este script toma los
mismos CSV de B1_measure_latency.py y calcula, para cada frame, la edad
del mapa de profundidad EN MILISEGUNDOS:

    staleness_ms = t_rel_s(frame actual) - t_rel_s(último frame donde
                   corrió la profundidad)

Qué reporta:
  * Distribución de la edad del mapa: media, p50, p95, p99, máximo (ms).
  * Peor caso teórico: depth_every x p99 del tiempo de frame.
  * Error de posición inducido:  error_pos = v_rel x t_staleness
    para v_rel = 1.5, 3.0 y 4.5 m/s.

Uso:
    python3 B2_analyze_staleness.py salidas/B1_*.csv
    python3 B2_analyze_staleness.py salidas/B1_escena1.csv --depth-every 15

El análisis puede correr en cualquier máquina (no necesita el Jetson).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
V_REL_DEFAULT = [1.5, 3.0, 4.5]  # m/s: peatón estático, dos peatones, ciclista


def fmt(x, nd=2):
    return f"{x:.{nd}f}" if np.isfinite(x) else "-"


def main():
    ap = argparse.ArgumentParser(description="B2 - Staleness del mapa de profundidad")
    ap.add_argument("csvs", nargs="+", help="CSV(s) de B1_measure_latency.py")
    ap.add_argument("--warmup", type=int, default=200,
                    help="Frames a descartar al inicio de CADA corrida (default: 200)")
    ap.add_argument("--depth-every", type=int, default=15,
                    help="Intervalo N de cómputo de profundidad usado en la "
                         "corrida (para el peor caso teórico; default: 15)")
    ap.add_argument("--vrel", type=float, nargs="+", default=V_REL_DEFAULT,
                    help="Velocidades relativas en m/s (default: 1.5 3.0 4.5)")
    ap.add_argument("--out", default=None,
                    help="CSV resumen (default: salidas/B2_staleness.csv)")
    args = ap.parse_args()

    partes = []
    for f in args.csvs:
        f = Path(f)
        if not f.exists():
            sys.exit(f"[ERROR] No existe: {f}")
        df = pd.read_csv(f, comment="#")
        for col in ["t_rel_s", "corrio_profundidad", "edad_mapa_frames", "t_total_ms"]:
            if col not in df.columns:
                sys.exit(f"[ERROR] {f.name}: falta la columna '{col}'.")
        df = df.iloc[args.warmup:].copy()

        # Edad temporal del mapa: tiempo desde el último frame con profundidad
        t_ult_depth = df["t_rel_s"].where(df["corrio_profundidad"] == 1).ffill()
        df["staleness_ms"] = (df["t_rel_s"] - t_ult_depth) * 1000.0
        df["corrida"] = f.stem
        partes.append(df)
        print(f"[INFO] {f.name}: {len(df)} frames analizados "
              f"(warmup={args.warmup} descartados).")

    df = pd.concat(partes, ignore_index=True)

    # Frames con mapa válido (staleness no-NaN). Incluye los frames donde la
    # profundidad corre (staleness = 0), porque el mapa está fresco ahí.
    st = df["staleness_ms"].dropna().to_numpy()
    if len(st) == 0:
        sys.exit("[ERROR] Ningún frame tiene mapa de profundidad válido "
                 "(¿corrió Lite-Mono en algún frame?).")

    p99_frame = float(np.percentile(
        pd.to_numeric(df["t_total_ms"], errors="coerce").dropna(), 99))
    peor_caso_teorico_ms = args.depth_every * p99_frame

    media = float(st.mean())
    p50 = float(np.percentile(st, 50))
    p95 = float(np.percentile(st, 95))
    p99 = float(np.percentile(st, 99))
    maximo = float(st.max())

    edad_frames = pd.to_numeric(df["edad_mapa_frames"], errors="coerce").dropna()

    # ---------------- Salida ----------------
    print("\n" + "=" * 70)
    print("B2 - Edad (staleness) del mapa de profundidad, en milisegundos")
    print("=" * 70)
    print(f"  Frames con mapa válido (n) : {len(st)}")
    print(f"  Media                      : {fmt(media)} ms")
    print(f"  p50                        : {fmt(p50)} ms")
    print(f"  p95                        : {fmt(p95)} ms")
    print(f"  p99                        : {fmt(p99)} ms")
    print(f"  Máximo                     : {fmt(maximo)} ms")
    print(f"  Peor caso teórico          : {fmt(peor_caso_teorico_ms)} ms "
          f"({args.depth_every} x p99 del tiempo de frame = {fmt(p99_frame)} ms)")
    print("-" * 70)
    print("  Edad del mapa en frames (referencia):")
    print(f"  media={fmt(edad_frames.mean())}  p95={fmt(np.percentile(edad_frames, 95))}"
          f"  máx={fmt(edad_frames.max())}")
    print("=" * 70)

    print("\nError de posición inducido:  error_pos = v_rel x t_staleness")
    print(f"{'v_rel (m/s)':<12}{'escenario':<38}"
          f"{'@media':>10}{'@p95':>10}{'@máx':>10}{'@peor teórico':>15}")
    print("-" * 95)
    escenarios = {1.5: "peatón estático, obstáculo acercándose",
                  3.0: "dos peatones en sentidos opuestos",
                  4.5: "ciclista"}
    filas_error = []
    for v in args.vrel:
        esc = escenarios.get(v, "")
        e_media = v * media / 1000.0
        e_p95 = v * p95 / 1000.0
        e_max = v * maximo / 1000.0
        e_peor = v * peor_caso_teorico_ms / 1000.0
        print(f"{v:<12.1f}{esc:<38}{fmt(e_media):>9}m{fmt(e_p95):>9}m"
              f"{fmt(e_max):>9}m{fmt(e_peor):>14}m")
        filas_error.append({"v_rel_ms": v, "escenario": esc,
                            "error_media_m": round(e_media, 3),
                            "error_p95_m": round(e_p95, 3),
                            "error_max_m": round(e_max, 3),
                            "error_peor_teorico_m": round(e_peor, 3)})
    print("-" * 95)

    # ---------------- Guardar resumen ----------------
    out = Path(args.out) if args.out else SCRIPT_DIR / "salidas" / "B2_staleness.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    resumen = pd.DataFrame([
        {"metrica": "staleness_media_ms", "valor": round(media, 3)},
        {"metrica": "staleness_p50_ms", "valor": round(p50, 3)},
        {"metrica": "staleness_p95_ms", "valor": round(p95, 3)},
        {"metrica": "staleness_p99_ms", "valor": round(p99, 3)},
        {"metrica": "staleness_max_ms", "valor": round(maximo, 3)},
        {"metrica": "peor_caso_teorico_ms", "valor": round(peor_caso_teorico_ms, 3)},
        {"metrica": "p99_t_total_frame_ms", "valor": round(p99_frame, 3)},
        {"metrica": "edad_mapa_frames_media", "valor": round(float(edad_frames.mean()), 3)},
        {"metrica": "edad_mapa_frames_max", "valor": int(edad_frames.max())},
        {"metrica": "n_frames_con_mapa", "valor": len(st)},
        {"metrica": "warmup_descartado", "valor": args.warmup},
        {"metrica": "depth_every", "valor": args.depth_every},
    ])
    with open(out, "w") as fh:
        resumen.to_csv(fh, index=False)
        fh.write("\n# error_pos = v_rel x t_staleness (m)\n")
        pd.DataFrame(filas_error).to_csv(fh, index=False)
    print(f"\n[OK] Resumen guardado en: {out}")


if __name__ == "__main__":
    main()
