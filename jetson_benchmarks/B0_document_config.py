#!/usr/bin/env python3
"""
B0 - Fijar y documentar la configuración del Jetson ANTES de medir.
Bloque B / Protocolo experimental IEEE-ESL-Jun-26-0482

Captura: modo nvpmodel activo, estado de relojes, versión de
JetPack/L4T/CUDA/TensorRT y bibliotecas del pipeline, y lo guarda todo
en un archivo de texto (también lo muestra en pantalla).

Uso (EN EL JETSON):
    python3 B0_document_config.py                      # salidas/B0_config_<ts>.txt
    python3 B0_document_config.py --out mi_config.txt  # ruta personalizada

CRÍTICO: el modo "NV Power Mode" que imprime nvpmodel -q debe quedar
escrito en el paper. Sin él, los FPS no son comparables entre modos.
"""
import argparse
import importlib
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def run(cmd):
    """Ejecuta un comando y devuelve su salida (o el error). Nunca lanza."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        out = (r.stdout + r.stderr).strip()
        return out if out else "(sin salida)"
    except FileNotFoundError:
        return f"(comando no encontrado: {cmd[0]})"
    except Exception as e:
        return f"(error ejecutando {' '.join(cmd)}: {e})"


def seccion(titulo, lineas):
    return f"\n===== {titulo} =====\n" + "\n".join(lineas)


def python_libs():
    lineas = []
    for mod in ["torch", "onnxruntime", "ultralytics", "cv2", "numpy"]:
        try:
            m = importlib.import_module(mod)
            lineas.append(f"{mod}: {getattr(m, '__version__', '?')}")
        except Exception as e:
            lineas.append(f"{mod}: no disponible ({e})")
    try:
        import onnxruntime as ort
        lineas.append(f"onnxruntime providers: {ort.get_available_providers()}")
    except Exception:
        pass
    try:
        import torch
        lineas.append(f"torch.cuda disponible: {torch.cuda.is_available()} "
                      f"| CUDA de torch: {torch.version.cuda}")
    except Exception:
        pass
    return lineas


def cpu_governors():
    lineas = []
    for f in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor")):
        try:
            lineas.append(f"{f}: {f.read_text().strip()}")
        except Exception:
            pass
    return lineas or ["(no se pudo leer scaling_governor)"]


def main():
    ap = argparse.ArgumentParser(description="B0 - Documentar configuración del Jetson")
    ap.add_argument("--out", default=None, help="Archivo de salida "
                    "(default: salidas/B0_config_<timestamp>.txt)")
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else SCRIPT_DIR / "salidas" / f"B0_config_{ts}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)

    bloques = []
    bloques.append(seccion("Fecha y sistema", [
        datetime.now().isoformat(timespec="seconds"),
        run(["uname", "-a"]),
        run(["cat", "/etc/nv_tegra_release"]),
    ]))
    bloques.append(seccion("Modo de potencia activo (sudo nvpmodel -q)",
                           [run(["sudo", "nvpmodel", "-q"])]))
    bloques.append(seccion("Estado de relojes (sudo jetson_clocks --show)",
                           [run(["sudo", "jetson_clocks", "--show"])]))
    if shutil.which("jetson_release"):
        bloques.append(seccion("jetson_release (JetPack / L4T / CUDA / TensorRT)",
                               [run(["jetson_release", "-v"])]))
    else:
        bloques.append(seccion("jetson_release", ["no instalado "
                               "(ver /etc/nv_tegra_release arriba)"]))
    bloques.append(seccion("CUDA", [
        run(["nvcc", "--version"]) if shutil.which("nvcc") else "nvcc no en PATH",
        Path("/usr/local/cuda/version.json").read_text().strip()
        if Path("/usr/local/cuda/version.json").exists() else "(sin version.json)",
    ]))
    bloques.append(seccion("TensorRT", [
        run(["bash", "-c", "dpkg -l | grep -i tensorrt"]),
        run([sys.executable, "-c", "import tensorrt; print('tensorrt (python):', tensorrt.__version__)"]),
    ]))
    bloques.append(seccion("Bibliotecas Python del pipeline", python_libs()))
    bloques.append(seccion("Gobernador de CPU", cpu_governors()))
    bloques.append(seccion("Memoria", [run(["free", "-h"])]))

    texto = "\n".join(bloques) + "\n"
    print(texto)
    out.write_text(texto)

    print(f"[B0] Configuración guardada en: {out}")
    print("[B0] ANOTA en el paper el modo nvpmodel activo "
          "(línea 'NV Power Mode' de arriba).")


if __name__ == "__main__":
    main()
