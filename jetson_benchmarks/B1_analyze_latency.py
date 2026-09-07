#!/usr/bin/env python3
"""
B1 - Análisis de latencia por frame.
Bloque B / Protocolo experimental IEEE-ESL-Jun-26-0482

Lee uno o más CSV generados por B1_measure_latency.py, descarta los
primeros N frames de CADA corrida (calentamiento de TensorRT) y produce
la tabla que pide el protocolo:

    Métrica            Frames solo-detección | Frames con profundidad | Global
    Media (ms)
    p50 (ms)
    p95 (ms)
    p99 (ms)
    Máximo (ms)
    FPS equivalente
    Frames medidos (n)

Uso:
    python3 B1_analyze_latency.py salidas/B1_escena1.csv salidas/B1_escena2.csv salidas/B1_escena3.csv
    python3 B1_analyze_latency.py salidas/B1_*.csv --warmup 200

El análisis puede correr en cualquier máquina (no necesita el Jetson):
basta copiar los CSV.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent

REQUIRED_COLS = {"frame_id", "t_captura_ms", "t_deteccion_ms",
                 "t_profundidad_ms", "t_fusion_ms", "t_total_ms",
                 "corrio_profundidad", "edad_mapa_frames", "t_rel_s"}


def stats_dict(s):
    s = pd.to_numeric(s, errors="coerce").dropna().to_numpy()
    n = len(s)
    if n == 0:
        return dict(n=0, media=np.nan, p50=np.nan, p95=np.nan,
                    p99=np.nan, maximo=np.nan, fps=np.nan)
    media = float(s.mean())
    return dict(
        n=n,
        media=media,
        p50=float(np.percentile(s, 50)),
        p95=float(np.percentile(s, 95)),
        p99=float(np.percentile(s, 99)),
        maximo=float(s.max()),
        fps=1000.0 / media if media > 0 else np.nan,
    )


def fmt(x, nd=2):
    return f"{x:.{nd}f}" if np.isfinite(x) else "-"


def cargar(csvs, warmup):
    """Lee los CSV, descarta `warmup` frames por corrida y concatena."""
    frames = []
    for f in csvs:
        f = Path(f)
        if not f.exists():
            sys.exit(f"[ERROR] No existe: {f}")
        df = pd.read_csv(f, comment="#")
        faltan = REQUIRED_COLS - set(df.columns)
        if faltan:
            sys.exit(f"[ERROR] {f.name}: faltan columnas {faltan}. "
                     "¿El CSV vino de B1_measure_latency.py?")
        n_total = len(df)
        df = df.iloc[warmup:].copy()
        df["corrida"] = f.stem
        if len(df) < 3000:
            print(f"[WARN] {f.name}: quedan {len(df)} frames tras el warmup "
                  f"(el protocolo pide >= 3000 por video).")
        print(f"[INFO] {f.name}: {n_total} frames totales, "
              f"{len(df)} tras descartar warmup ({warmup}).")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description="B1 - Análisis de latencia por frame")
    ap.add_argument("csvs", nargs="+", help="CSV(s) de B1_measure_latency.py")
    ap.add_argument("--warmup", type=int, default=200,
                    help="Frames a descartar al inicio de CADA corrida (default: 200)")
    ap.add_argument("--out", default=None,
                    help="CSV resumen (default: salidas/B1_tabla_latencia.csv)")
    args = ap.parse_args()

    df = cargar(args.csvs, args.warmup)
    if len(df) == 0:
        sys.exit("[ERROR] No quedaron frames tras el warmup.")

    # ---------------- Tabla principal (t_total_ms) ----------------
    grupos = {
        "Frames solo-detección": df[df["corrio_profundidad"] == 0],
        "Frames con profundidad": df[df["corrio_profundidad"] == 1],
        "Global": df,
    }
    tabla = {nombre: stats_dict(g["t_total_ms"]) for nombre, g in grupos.items()}

    filas = [
        ("Media (ms)",         lambda s: fmt(s["media"])),
        ("p50 (ms)",           lambda s: fmt(s["p50"])),
        ("p95 (ms)",           lambda s: fmt(s["p95"])),
        ("p99 (ms)",           lambda s: fmt(s["p99"])),
        ("Máximo (ms)",        lambda s: fmt(s["maximo"])),
        ("FPS equivalente",    lambda s: fmt(s["fps"])),
        ("Frames medidos (n)", lambda s: str(s["n"])),
    ]
    cols = list(tabla.keys())

    print("\n" + "=" * 78)
    print("TABLA B1 - Latencia por frame (t_total_ms), warmup descartado: "
          f"{args.warmup} frames/corrida")
    print("=" * 78)
    header = f"{'Métrica':<20}" + "".join(f"{c:>26}" for c in cols)
    print(header)
    print("-" * len(header))
    for etiqueta, fn in filas:
        print(f"{etiqueta:<20}" + "".join(f"{fn(tabla[c]):>26}" for c in cols))
    print("=" * 78)
    print("Nota: 'FPS equivalente' = 1000/media del grupo. En 'Frames con")
    print("profundidad' es la tasa que tendría el pipeline si Lite-Mono")
    print("corriera en TODOS los frames (peor caso sostenido).")

    # ---------------- Desglose por etapa (medias) ----------------
    print("\nDesglose por etapa - medias (ms):")
    for nombre, g in grupos.items():
        m_cap = pd.to_numeric(g["t_captura_ms"], errors="coerce").mean()
        m_det = pd.to_numeric(g["t_deteccion_ms"], errors="coerce").mean()
        m_pro = pd.to_numeric(g.loc[g["corrio_profundidad"] == 1,
                                    "t_profundidad_ms"], errors="coerce").mean()
        m_fus = pd.to_numeric(g["t_fusion_ms"], errors="coerce").mean()
        print(f"  {nombre:<26} captura={fmt(m_cap):>7}  detección={fmt(m_det):>7}  "
              f"profundidad={fmt(m_pro):>7}  fusión={fmt(m_fus):>7}")

    # ---------------- Estadísticos por corrida ----------------
    print("\nPor corrida (t_total_ms):")
    for corrida, g in df.groupby("corrida"):
        s = stats_dict(g["t_total_ms"])
        share = 100 * (g["corrio_profundidad"] == 1).mean()
        print(f"  {corrida:<40} n={s['n']:<6} media={fmt(s['media']):>7} ms  "
              f"p95={fmt(s['p95']):>7}  p99={fmt(s['p99']):>7}  "
              f"máx={fmt(s['maximo']):>7}  ({share:.1f}% frames con profundidad)")

    # ---------------- Guardar resumen ----------------
    out = Path(args.out) if args.out else SCRIPT_DIR / "salidas" / "B1_tabla_latencia.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    resumen = pd.DataFrame(
        [{"metrica": etq, **{c: fn(tabla[c]) for c in cols}} for etq, fn in filas]
    )
    resumen.to_csv(out, index=False)
    print(f"\n[OK] Resumen guardado en: {out}")


if __name__ == "__main__":
    main()
