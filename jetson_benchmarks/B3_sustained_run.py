#!/usr/bin/env python3
"""
B3 - Corrida sostenida (default: 30 minutos) del pipeline completo en
bucle, con registro en paralelo de tegrastats.
Bloque B / Protocolo experimental IEEE-ESL-Jun-26-0482

Hace, en orden:
  1. Documenta la configuración (llama a B0_document_config.py).
  2. Arranca tegrastats --interval 100 --logfile <log> en segundo plano.
  3. Corre B1_measure_latency.py con el video en bucle durante N segundos,
     registrando un frame por renglón en un CSV.
  4. Detiene tegrastats y deja todo en salidas/B3_<timestamp>/.

Uso (EN EL JETSON):
    python3 B3_sustained_run.py /ruta/al/video.mp4
    python3 B3_sustained_run.py /ruta/al/video.mp4 --seconds 1800 --engine 9s_fp16.engine

Si el pipeline corre DENTRO de Docker (tegrastats no existe en el contenedor):
    python3 B3_sustained_run.py /ruta/al/video.mp4 --sin-tegrastats
    # y en otra terminal DEL HOST:
    #   tegrastats --interval 100 --logfile <ruta que imprime el script>

Después, analiza con:
    python3 B3_analyze_tegrastats.py --tegrastats <log> --frames <csv>
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description="B3 - Corrida sostenida + tegrastats")
    ap.add_argument("video", help="Video a procesar en bucle")
    ap.add_argument("--seconds", type=float, default=1800,
                    help="Duración de la corrida en segundos (default: 1800 = 30 min)")
    ap.add_argument("--engine", default=None,
                    help="Modelo YOLO (.engine/.pt); se pasa tal cual a B1_measure_latency.py")
    ap.add_argument("--interval-ms", type=int, default=100,
                    help="Intervalo de muestreo de tegrastats (default: 100 ms)")
    ap.add_argument("--sin-tegrastats", action="store_true",
                    help="NO lanzar tegrastats (p. ej. si el pipeline corre dentro "
                         "de Docker). Corre tegrastats manualmente en el host con: "
                         "tegrastats --interval 100 --logfile tegrastats_30min.log")
    args = ap.parse_args()

    if not Path(args.video).exists():
        sys.exit(f"[ERROR] Video no encontrado: {args.video}")

    # tegrastats: buscar en PATH y en su ubicación habitual del Jetson
    import shutil
    tegra_bin = shutil.which("tegrastats")
    if tegra_bin is None and Path("/usr/bin/tegrastats").exists():
        tegra_bin = "/usr/bin/tegrastats"
    if tegra_bin is None and not args.sin_tegrastats:
        sys.exit("[ERROR] tegrastats no está en PATH ni en /usr/bin.\n"
                 "  - Si estás en el host Jetson: verifica con 'which tegrastats'.\n"
                 "  - Si el pipeline corre dentro de Docker: usa --sin-tegrastats y\n"
                 "    corre tegrastats manualmente en el host (ver mensaje al iniciar).")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = SCRIPT_DIR / "salidas" / f"B3_{ts}"
    outdir.mkdir(parents=True, exist_ok=True)
    tegra_log = outdir / "tegrastats_30min.log"
    frames_csv = outdir / "B3_frames_30min.csv"

    # 1) Documentar configuración (B0)
    print("[B3] Documentando configuración (B0)...")
    subprocess.run([sys.executable, str(SCRIPT_DIR / "B0_document_config.py"),
                    "--out", str(outdir / "B0_config.txt")])

    # 2) tegrastats en segundo plano
    tegra = None
    if args.sin_tegrastats:
        print("[B3] Modo --sin-tegrastats: NO se lanzó tegrastats.")
        print("[B3] >>> En OTRA terminal DEL HOST Jetson, corre AHORA:")
        print(f"     tegrastats --interval {args.interval_ms} --logfile {tegra_log}")
        print("     y detenla con Ctrl+C cuando esta corrida termine.")
        input("[B3] Presiona ENTER cuando tegrastats ya esté corriendo en el host...")
    else:
        print(f"[B3] Iniciando tegrastats ({args.interval_ms} ms) -> {tegra_log}")
        tegra = subprocess.Popen(
            [tegra_bin, "--interval", str(args.interval_ms),
             "--logfile", str(tegra_log)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    t0 = time.time()
    rc = 1
    try:
        # 3) Pipeline completo en bucle
        print(f"[B3] Corriendo pipeline en bucle durante {args.seconds:.0f} s "
              f"-> {frames_csv}")
        cmd = [sys.executable, str(SCRIPT_DIR / "B1_measure_latency.py"),
               "--video", args.video, "--loop",
               "--seconds", str(args.seconds), "--out", str(frames_csv)]
        if args.engine:
            cmd += ["--engine", args.engine]
        rc = subprocess.run(cmd).returncode
    except KeyboardInterrupt:
        print("\n[B3] Interrumpido por el usuario.")
    finally:
        # 4) Detener tegrastats (si lo lanzamos nosotros)
        if tegra is not None:
            tegra.terminate()
            try:
                tegra.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tegra.kill()
        else:
            print("[B3] Recuerda detener tegrastats en el host (Ctrl+C).")

    dur = time.time() - t0
    print(f"\n[B3] Corrida terminada ({dur / 60:.1f} min, rc={rc}).")
    print(f"  tegrastats: {tegra_log}")
    print(f"  frames:     {frames_csv}")
    print("[SIGUIENTE PASO]")
    print(f"  python3 {SCRIPT_DIR / 'B3_analyze_tegrastats.py'} \\")
    print(f"      --tegrastats {tegra_log} --frames {frames_csv}")


if __name__ == "__main__":
    main()
