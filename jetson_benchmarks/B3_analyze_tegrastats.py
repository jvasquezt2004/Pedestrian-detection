#!/usr/bin/env python3
"""
B3 - Análisis de potencia, memoria y estabilidad térmica.
Bloque B / Protocolo experimental IEEE-ESL-Jun-26-0482

Parsea el log de tegrastats de la corrida sostenida y el CSV por frame
de B1_measure_latency.py, y reporta:

  * Potencia media y pico de tarjeta (VDD_IN), más VDD_CPU_GPU_CV y VDD_SOC.
  * Energía por frame (J/frame) = P_media / FPS_media.
  * FPS/W = FPS_media / P_media   (comparable con la literatura, p. ej.
    Suchý & Turjaník reportan 1.0597 FPS/W en un Orin NX 16 GB).
  * Memoria RAM pico (GB).
  * Temperatura tj inicial -> final (°C).
  * Detección de throttling (caída de GR3D_FREQ o de FPS).
  * FPS en el minuto 1 vs. minuto 30 (criterio: sostenerse >= 95 %).
  * Figura: FPS y temperatura tj contra tiempo, doble eje, 30 min.

Uso:
    python3 B3_analyze_tegrastats.py \
        --tegrastats salidas/B3_20260601_120000/tegrastats_30min.log \
        --frames     salidas/B3_20260601_120000/B3_frames_30min.csv

El análisis puede correr en cualquier máquina (no necesita el Jetson).
Requiere: numpy, pandas y matplotlib (solo para la figura).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent

RE_RAM = re.compile(r"RAM\s+(\d+)/(\d+)MB")
RE_GR3D = re.compile(r"GR3D_FREQ\s+(\d+)%(?:@(\d+))?")


def re_temp(name):
    # Temperaturas tipo "cpu@54.5C" / "CPU@54.5C" (case-insensitive).
    # No choca con "CPU [4%@1420,...]" (utilización) porque ahí hay espacio y '['.
    return re.compile(r"(?i)\b" + name + r"@(-?[\d.]+)C")


def re_vdd(name):
    return re.compile(r"\b" + name + r"\s+(\d+)mW")


RE_CPU_T = re_temp("cpu")
RE_GPU_T = re_temp("gpu")
RE_TJ = re_temp("tj")
RE_VDD_IN = re_vdd("VDD_IN")
RE_VDD_CGC = re_vdd("VDD_CPU_GPU_CV")
RE_VDD_SOC = re_vdd("VDD_SOC")


def parsear_tegrastats(log_path, interval_ms):
    filas = []
    with open(log_path, errors="replace") as fh:
        for linea in fh:
            m_ram = RE_RAM.search(linea)
            m_gr3d = RE_GR3D.search(linea)
            m_cpu = RE_CPU_T.search(linea)
            m_gpu = RE_GPU_T.search(linea)
            m_tj = RE_TJ.search(linea)
            m_in = RE_VDD_IN.search(linea)
            m_cgc = RE_VDD_CGC.search(linea)
            m_soc = RE_VDD_SOC.search(linea)
            if not any([m_ram, m_gr3d, m_tj, m_in]):
                continue  # línea no-tegrastats (encabezados, ruido)
            filas.append({
                "ram_used_mb": int(m_ram.group(1)) if m_ram else np.nan,
                "ram_total_mb": int(m_ram.group(2)) if m_ram else np.nan,
                "gr3d_pct": int(m_gr3d.group(1)) if m_gr3d else np.nan,
                "gr3d_mhz": int(m_gr3d.group(2)) if (m_gr3d and m_gr3d.group(2)) else np.nan,
                "cpu_c": float(m_cpu.group(1)) if m_cpu else np.nan,
                "gpu_c": float(m_gpu.group(1)) if m_gpu else np.nan,
                "tj_c": float(m_tj.group(1)) if m_tj else np.nan,
                "vdd_in_mw": int(m_in.group(1)) if m_in else np.nan,
                "vdd_cpu_gpu_cv_mw": int(m_cgc.group(1)) if m_cgc else np.nan,
                "vdd_soc_mw": int(m_soc.group(1)) if m_soc else np.nan,
            })
    if not filas:
        sys.exit(f"[ERROR] No se pudo parsear ninguna línea de {log_path}. "
                 "¿Es un log de tegrastats?")
    df = pd.DataFrame(filas)
    df["t_s"] = np.arange(len(df)) * (interval_ms / 1000.0)
    return df


def fmt(x, nd=2):
    return f"{x:.{nd}f}" if np.isfinite(x) else "-"


def ventana_fps(frames, t_lo, t_hi):
    """FPS medio de los frames con t_rel_s en [t_lo, t_hi)."""
    sel = frames[(frames["t_rel_s"] >= t_lo) & (frames["t_rel_s"] < t_hi)]
    dur = t_hi - t_lo
    return len(sel) / dur if dur > 0 else np.nan, len(sel)


def main():
    ap = argparse.ArgumentParser(description="B3 - Potencia, memoria y estabilidad térmica")
    ap.add_argument("--tegrastats", required=True, help="Log de tegrastats")
    ap.add_argument("--frames", required=True, help="CSV por frame de la corrida (B1)")
    ap.add_argument("--interval-ms", type=int, default=100,
                    help="Intervalo de tegrastats usado en la corrida (default: 100)")
    ap.add_argument("--warmup", type=int, default=200,
                    help="Frames iniciales descartados para FPS/energía (default: 200)")
    ap.add_argument("--outdir", default=None,
                    help="Dónde guardar figura y resumen (default: carpeta del log)")
    args = ap.parse_args()

    tegra = parsear_tegrastats(args.tegrastats, args.interval_ms)
    frames = pd.read_csv(args.frames, comment="#")
    frames["t_rel_s"] = pd.to_numeric(frames["t_rel_s"], errors="coerce")
    frames["t_total_ms"] = pd.to_numeric(frames["t_total_ms"], errors="coerce")
    frames = frames.dropna(subset=["t_rel_s", "t_total_ms"])
    frames_post = frames.iloc[args.warmup:].copy()  # sin calentamiento TRT

    outdir = Path(args.outdir) if args.outdir else Path(args.tegrastats).parent
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------------- Potencia ----------------
    p_in = tegra["vdd_in_mw"].dropna() / 1000.0  # W
    p_media = float(p_in.mean())
    p_pico = float(p_in.max())
    p_p95 = float(np.percentile(p_in, 95))
    p_cgc = float(tegra["vdd_cpu_gpu_cv_mw"].dropna().mean() / 1000.0)
    p_soc = float(tegra["vdd_soc_mw"].dropna().mean() / 1000.0)

    # ---------------- FPS (post-warmup) ----------------
    t_total = frames_post["t_total_ms"]
    fps_media = float(1000.0 / t_total.mean())
    t_min = float(frames_post["t_rel_s"].min())
    t_max = float(frames_post["t_rel_s"].max())
    fps_min1, n_min1 = ventana_fps(frames_post, t_min, t_min + 60)
    fps_min30, n_min30 = ventana_fps(frames_post, t_max - 60, t_max + 1e-6)
    ratio_fps = fps_min30 / fps_min1 if fps_min1 > 0 else np.nan

    # ---------------- Energía ----------------
    energia_frame = p_media / fps_media if fps_media > 0 else np.nan  # J/frame
    fps_por_w = fps_media / p_media if p_media > 0 else np.nan

    # ---------------- Memoria ----------------
    ram_pico_gb = float(tegra["ram_used_mb"].max() / 1024.0)
    ram_total_gb = float(tegra["ram_total_mb"].max() / 1024.0)

    # ---------------- Temperatura ----------------
    tj = tegra["tj_c"] if tegra["tj_c"].notna().any() else tegra["cpu_c"]
    tj_ini = float(tj[tegra["t_s"] <= 10].mean())
    tj_fin = float(tj[tegra["t_s"] >= tegra["t_s"].max() - 10].mean())
    tj_max = float(tj.max())

    # ---------------- Throttling ----------------
    gr3d = tegra["gr3d_pct"].dropna()
    gr3d_ini = float(gr3d[tegra["t_s"] <= 60].mean())
    gr3d_fin = float(gr3d[tegra["t_s"] >= tegra["t_s"].max() - 60].mean())
    caida_gr3d = (gr3d_ini - gr3d_fin) / gr3d_ini if gr3d_ini > 0 else 0.0
    caida_fps = 1.0 - ratio_fps if np.isfinite(ratio_fps) else 0.0
    throttling = bool((ratio_fps < 0.95) or (caida_gr3d > 0.05))

    # ---------------- Reporte ----------------
    print("\n" + "=" * 74)
    print("B3 - Potencia, memoria y estabilidad térmica "
          f"({tegra['t_s'].max() / 60:.1f} min muestreados, "
          f"{len(frames_post)} frames post-warmup)")
    print("=" * 74)
    print(f"  Potencia media de tarjeta (VDD_IN) : {fmt(p_media)} W")
    print(f"  Potencia pico (VDD_IN)             : {fmt(p_pico)} W  "
          f"(p95: {fmt(p_p95)} W)")
    print(f"  VDD_CPU_GPU_CV media               : {fmt(p_cgc)} W")
    print(f"  VDD_SOC media                      : {fmt(p_soc)} W")
    print(f"  FPS medio (post-warmup)            : {fmt(fps_media)}")
    print(f"  Energía por frame                  : {fmt(energia_frame, 4)} J/frame")
    print(f"  FPS/W                              : {fmt(fps_por_w, 4)}  "
          f"(comparable con literatura; Suchý & Turjaník: 1.0597 en Orin NX 16 GB)")
    print(f"  Memoria RAM pico                   : {fmt(ram_pico_gb)} GB "
          f"de {fmt(ram_total_gb)} GB")
    print(f"  Temperatura tj inicial -> final    : {fmt(tj_ini, 1)} -> {fmt(tj_fin, 1)} °C "
          f"(máx: {fmt(tj_max, 1)} °C)")
    print(f"  GPU (GR3D_FREQ) min1 -> min30      : {fmt(gr3d_ini, 1)}% -> {fmt(gr3d_fin, 1)}%")
    print(f"  FPS minuto 1 (n={n_min1})           : {fmt(fps_min1)}")
    print(f"  FPS minuto 30 (n={n_min30})          : {fmt(fps_min30)}")
    print(f"  FPS min30 / min1                   : {fmt(100 * ratio_fps, 1)} % "
          f"(criterio: >= 95 %)")
    print(f"  ¿Hubo throttling?                  : "
          f"{'SÍ' if throttling else 'no'}  "
          f"(caída FPS: {fmt(100 * caida_fps, 1)} %, caída GR3D: {fmt(100 * caida_gr3d, 1)} %)")
    print("=" * 74)

    # ---------------- Figura: FPS y tj vs tiempo (doble eje) ----------------
    fig_path = outdir / "B3_fps_tj_30min.png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fps_s = frames_post.groupby(frames_post["t_rel_s"].astype(int)).size()
        t_fps_min = (fps_s.index.to_numpy() + 0.5) / 60.0
        t_tj_min = tegra["t_s"].to_numpy() / 60.0

        fig, ax1 = plt.subplots(figsize=(10, 4.5))
        ax1.plot(t_fps_min, fps_s.to_numpy(), color="tab:blue",
                 lw=0.8, alpha=0.35)
        ax1.plot(t_fps_min, fps_s.rolling(10, center=True, min_periods=1).mean(),
                 color="tab:blue", lw=1.8, label="FPS (media móvil 10 s)")
        ax1.set_xlabel("Tiempo (min)")
        ax1.set_ylabel("FPS", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:blue")
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(t_tj_min, tj.to_numpy(), color="tab:red", lw=1.2,
                 label="Temperatura tj")
        ax2.set_ylabel("Temperatura tj (°C)", color="tab:red")
        ax2.tick_params(axis="y", labelcolor="tab:red")

        fig.suptitle("Corrida sostenida: FPS y temperatura tj vs. tiempo")
        fig.tight_layout()
        fig.savefig(fig_path, dpi=150)
        print(f"[OK] Figura guardada en: {fig_path}")
    except ImportError:
        print("[WARN] matplotlib no instalado; se omite la figura. "
              "Instálalo con: pip install matplotlib")

    # ---------------- Resumen CSV ----------------
    resumen = pd.DataFrame([
        {"metrica": "potencia_media_W", "valor": round(p_media, 3)},
        {"metrica": "potencia_pico_W", "valor": round(p_pico, 3)},
        {"metrica": "potencia_p95_W", "valor": round(p_p95, 3)},
        {"metrica": "vdd_cpu_gpu_cv_media_W", "valor": round(p_cgc, 3)},
        {"metrica": "vdd_soc_media_W", "valor": round(p_soc, 3)},
        {"metrica": "fps_medio_post_warmup", "valor": round(fps_media, 3)},
        {"metrica": "energia_por_frame_J", "valor": round(energia_frame, 5)},
        {"metrica": "fps_por_W", "valor": round(fps_por_w, 5)},
        {"metrica": "ram_pico_GB", "valor": round(ram_pico_gb, 3)},
        {"metrica": "ram_total_GB", "valor": round(ram_total_gb, 3)},
        {"metrica": "tj_inicial_C", "valor": round(tj_ini, 2)},
        {"metrica": "tj_final_C", "valor": round(tj_fin, 2)},
        {"metrica": "tj_max_C", "valor": round(tj_max, 2)},
        {"metrica": "gr3d_min1_pct", "valor": round(gr3d_ini, 2)},
        {"metrica": "gr3d_min30_pct", "valor": round(gr3d_fin, 2)},
        {"metrica": "fps_minuto_1", "valor": round(fps_min1, 3)},
        {"metrica": "fps_minuto_30", "valor": round(fps_min30, 3)},
        {"metrica": "fps_min30_sobre_min1_pct", "valor": round(100 * ratio_fps, 2)},
        {"metrica": "throttling", "valor": "si" if throttling else "no"},
        {"metrica": "frames_post_warmup", "valor": len(frames_post)},
        {"metrica": "duracion_muestreo_min", "valor": round(float(tegra['t_s'].max() / 60), 2)},
    ])
    resumen_path = outdir / "B3_resumen.csv"
    resumen.to_csv(resumen_path, index=False)
    print(f"[OK] Resumen guardado en: {resumen_path}")


if __name__ == "__main__":
    main()
