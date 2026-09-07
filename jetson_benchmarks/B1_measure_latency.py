#!/usr/bin/env python3
"""
B1 - Medición de latencia por frame desglosada.
Bloque B / Protocolo experimental IEEE-ESL-Jun-26-0482

Instrumenta el pipeline YOLO (TensorRT) + Lite-Mono (ONNX) replicando
EXACTAMENTE la lógica de los scripts del proyecto
(yolo_litemono_distance.py / yolo_litemono_camera.py: mismos umbrales,
mismo preprocesado, profundidad cada N frames) y escribe un CSV con un
renglón por frame:

    frame_id, t_captura_ms, t_deteccion_ms, t_profundidad_ms,
    t_fusion_ms, t_total_ms, corrio_profundidad, edad_mapa_frames,
    t_rel_s, n_detecciones, loop

Donde:
  t_captura_ms      : cap.read() (decodificación/adquisición del frame)
  t_deteccion_ms    : yolo.predict(...)
  t_profundidad_ms  : encoder+decoder Lite-Mono + extracción de profundidad
                      por caja (0.0 en los frames donde no corre)
  t_fusion_ms       : actualización del caché de profundidad + dibujo
  t_total_ms        : suma de las anteriores
  corrio_profundidad: 1 si Lite-Mono corrió en ese frame, 0 si no
  edad_mapa_frames  : frames desde la última corrida de profundidad
                      (0 en el frame en que corre; vacío si aún no hay mapa)
  t_rel_s           : sello del inicio del frame, en s desde el inicio de
                      la corrida (lo usan B2 para staleness y B3 para FPS(t))
  n_detecciones     : objetos detectados por YOLO en el frame
  loop              : vuelta al video (0 = primera)

Ejemplos (ejecutar EN EL JETSON):
  # Corrida de B1: un video con >= 3000 frames
  python3 B1_measure_latency.py --video /ruta/escena1.mp4 \
      --out salidas/B1_escena1.csv

  # Corrida sostenida de B3: 30 minutos con el video en bucle
  python3 B1_measure_latency.py --video /ruta/escena1.mp4 \
      --loop --seconds 1800 --out salidas/B3_frames_30min.csv

Notas:
  * Los primeros 200 frames de cada corrida son calentamiento de TensorRT.
    NO se eliminan aquí: se descartan en el análisis
    (B1_analyze_latency.py / B2_analyze_staleness.py, --warmup 200).
  * Usa el MISMO engine de YOLO con el que se reportaron los 44.16 ms
    (default: auto-detección 9s_fp16.engine -> 9s_int8.engine -> 9s.pt;
    fuerza uno con --engine).
"""
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# Los modelos se buscan relativos a la RAÍZ del proyecto (carpeta padre de
# esta carpeta jetson_benchmarks/), para que el script funcione desde
# cualquier directorio.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent

# ======================== CONFIGURACIÓN (idéntica al pipeline) ==============
LITE_MONO_HEIGHT = 192
LITE_MONO_WIDTH = 640
DEPTH_SCALE = 10.0

FONT = cv2.FONT_HERSHEY_SIMPLEX

CLASS_NAMES = [
    "person", "bicycle", "car", "motorbike", "bus", "train", "truck", "boat",
    "traffic_light", "bicycler", "braille_block", "guardrail", "white_line",
    "crosswalk", "signal_button", "signal_red", "signal_blue", "stairs",
    "handrail", "steps", "faregates", "train_ticket_machine", "shrubs",
    "tree", "vending_machine", "bathroom", "door", "elevator", "escalator",
    "bollard", "bus_stop_sign", "pole", "monument", "fence", "wall",
    "signboard", "flag", "postbox", "safety-cone"
]

COLORS = [
    (180, 50, 50),   (50, 180, 50),   (50, 50, 180),   (160, 160, 40),
    (160, 40, 160),  (40, 160, 160),  (120, 60, 20),   (20, 120, 60),
    (60, 20, 120),   (100, 100, 40),  (100, 40, 100),  (40, 100, 100),
    (140, 80, 30),   (140, 30, 80),   (80, 30, 140),   (30, 140, 80),
    (80, 140, 30),   (30, 80, 140),   (150, 100, 50),  (150, 50, 100),
    (50, 100, 150),  (100, 50, 150),  (120, 80, 60),   (60, 120, 80),
    (80, 60, 120),   (120, 40, 40),   (40, 120, 40),   (40, 40, 120),
    (100, 80, 80),   (80, 100, 80),   (80, 80, 100),   (110, 90, 50),
    (90, 110, 50),   (50, 90, 110),   (110, 50, 90),   (90, 50, 110),
    (50, 110, 90),   (130, 70, 70),   (70, 130, 70)
]

CSV_HEADER = [
    "frame_id", "t_captura_ms", "t_deteccion_ms", "t_profundidad_ms",
    "t_fusion_ms", "t_total_ms", "corrio_profundidad", "edad_mapa_frames",
    "t_rel_s", "n_detecciones", "loop",
]


# ======================== CARGA DE MODELOS ==================================

def resolve_yolo(engine_arg):
    """Devuelve la ruta del modelo YOLO a usar (mismo criterio que los
    scripts del proyecto, buscando en la raíz del proyecto)."""
    if engine_arg:
        p = Path(engine_arg)
        return p if p.is_absolute() else PROJECT_ROOT / p
    for cand in ["9s_fp16.engine", "9s_int8.engine", "9s.pt"]:
        if (PROJECT_ROOT / cand).exists():
            return PROJECT_ROOT / cand
    sys.exit("[ERROR] No se encontró ningún modelo YOLO en "
             f"{PROJECT_ROOT} (buscados: 9s_fp16.engine, 9s_int8.engine, 9s.pt). "
             "Usa --engine.")


def load_yolo(engine_arg):
    from ultralytics import YOLO
    path = resolve_yolo(engine_arg)
    print(f"[INFO] Cargando YOLO: {path.name}")
    return YOLO(str(path), task="detect"), path.name


def load_lite_mono_onnx():
    enc_onnx = PROJECT_ROOT / "lite-mono-8m_onnx" / "encoder.onnx"
    dec_onnx = PROJECT_ROOT / "lite-mono-8m_onnx" / "decoder.onnx"

    if enc_onnx.exists() and dec_onnx.exists():
        print("[INFO] Cargando Lite-Mono 8M ONNX (CUDA)")
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 4

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        encoder = ort.InferenceSession(str(enc_onnx), sess_options, providers=providers)
        decoder = ort.InferenceSession(str(dec_onnx), sess_options, providers=providers)
        return encoder, decoder

    print("[WARN] Lite-Mono ONNX no encontrado en "
          f"{PROJECT_ROOT / 'lite-mono-8m_onnx'}")
    return None, None


# ======================== PREPROCESADO E INFERENCIA =========================
# (Funciones copiadas verbatim del pipeline original: medir el sistema tal
#  cual está reportado, no una versión modificada.)

def preprocess_image(image_np, target_h, target_w):
    image = cv2.resize(image_np, (target_w, target_h))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.transpose(2, 0, 1)
    image = np.expand_dims(image, axis=0).astype(np.float32)
    return image / 255.0


_lite_mono_cache = {}


def estimate_depth_onnx_boxes(encoder, decoder, image_np, boxes, orig_h, orig_w):
    global _lite_mono_cache

    if "encoder_input" not in _lite_mono_cache:
        _lite_mono_cache["encoder_input"] = encoder.get_inputs()[0].name
        _lite_mono_cache["decoder_inputs"] = [decoder.get_inputs()[i].name for i in range(len(decoder.get_inputs()))]

    input_image = preprocess_image(image_np, LITE_MONO_HEIGHT, LITE_MONO_WIDTH)

    input_name = _lite_mono_cache["encoder_input"]
    features = encoder.run(None, {input_name: input_image})

    feat_names = _lite_mono_cache["decoder_inputs"]
    feat_dict = {feat_names[i]: features[i] for i in range(len(features))}
    disp = decoder.run(None, feat_dict)[0]
    disp = disp[0, 0]

    scale_x = LITE_MONO_WIDTH / orig_w
    scale_y = LITE_MONO_HEIGHT / orig_h

    box_depths = []
    for bbox in boxes:
        x1, y1, x2, y2 = bbox[:4]

        bx1 = int(x1 * scale_x)
        by1 = int(y1 * scale_y)
        bx2 = int(x2 * scale_x)
        by2 = int(y2 * scale_y)

        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(LITE_MONO_WIDTH, bx2), min(LITE_MONO_HEIGHT, by2)

        if bx2 > bx1 and by2 > by1:
            box_disp = disp[by1:by2, bx1:bx2]
            med_disp = np.median(box_disp)

            min_disp = 1 / 100.0
            max_disp = 1 / 0.1
            scaled_disp = min_disp + (max_disp - min_disp) * med_disp
            depth = 1 / scaled_disp
            box_depths.append(depth)
        else:
            box_depths.append(0.0)

    return np.array(box_depths)


# ======================== VISUALIZACIÓN (fusión) ============================

def draw_boxes_and_distance(image_np, detections, box_depths=None):
    image_draw = image_np.copy()

    if box_depths is None:
        box_depths = []

    for i, det in enumerate(detections):
        bbox = det.xyxy[0].cpu().numpy()
        conf = det.conf[0].cpu().numpy()
        cls_idx = int(det.cls[0].cpu().numpy())

        x1, y1, x2, y2 = map(int, bbox)
        color = COLORS[cls_idx % len(COLORS)]

        if len(box_depths) > i:
            distance = box_depths[i] * DEPTH_SCALE
            label = f"{CLASS_NAMES[cls_idx]} {conf:.2f} {distance:.1f}m"
        else:
            label = f"{CLASS_NAMES[cls_idx]} {conf:.2f}"

        cv2.rectangle(image_draw, (x1, y1), (x2, y2), color, 2)

        (label_w, label_h), baseline = cv2.getTextSize(label, FONT, 0.5, 1)
        cv2.rectangle(image_draw, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
        cv2.putText(image_draw, label, (x1, y1 - 5), FONT, 0.5, (255, 255, 255), 1)

    return image_draw


# ======================== BUCLE DE MEDICIÓN =================================

def main():
    ap = argparse.ArgumentParser(description="B1 - Latencia por frame desglosada")
    ap.add_argument("--video", required=True, help="Video de entrada")
    ap.add_argument("--out", default=None,
                    help="CSV de salida (default: salidas/B1_<video>_<ts>.csv)")
    ap.add_argument("--engine", default=None,
                    help="Modelo YOLO (.engine/.pt). Default: auto "
                         "(9s_fp16.engine -> 9s_int8.engine -> 9s.pt)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--depth-every", type=int, default=15,
                    help="Lite-Mono corre cada N frames (default: 15)")
    ap.add_argument("--loop", action="store_true",
                    help="Repite el video en bucle (para la corrida de 30 min de B3)")
    ap.add_argument("--seconds", type=float, default=None,
                    help="Duración máxima de la corrida en segundos")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="Número máximo de frames a procesar")
    args = ap.parse_args()

    if args.loop and not args.seconds:
        print("[WARN] --loop sin --seconds: la corrida solo termina con Ctrl+C.")

    video = Path(args.video)
    if not video.exists():
        sys.exit(f"[ERROR] Video no encontrado: {video}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = Path(args.out) if args.out else \
        SCRIPT_DIR / "salidas" / f"B1_{video.stem}_{ts}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    yolo_model, engine_name = load_yolo(args.engine)
    depth_model = load_lite_mono_onnx()
    if depth_model[0] is None:
        print("[WARN] Sin modelo de profundidad: todas las filas tendrán "
              "corrio_profundidad=0 (no sirve para B1/B2).")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"[ERROR] No se pudo abrir el video: {video}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[INFO] Video: {video} ({width}x{height}, {total_frames} frames)")
    print(f"[INFO] Engine YOLO: {engine_name} | imgsz={args.imgsz} "
          f"conf={args.conf} iou={args.iou} | depth cada {args.depth_every} frames")
    print(f"[INFO] CSV: {out_csv}")

    # Metadatos como comentarios al inicio del CSV (trazabilidad para el paper)
    meta = [
        f"# fecha: {datetime.now().isoformat(timespec='seconds')}",
        f"# video: {video.name}",
        f"# engine_yolo: {engine_name}",
        f"# imgsz: {args.imgsz} | conf: {args.conf} | iou: {args.iou}",
        f"# depth_every_n_frames: {args.depth_every}",
        f"# depth_model: lite-mono-8m_onnx ({LITE_MONO_WIDTH}x{LITE_MONO_HEIGHT})",
        f"# warmup_recomendado: 200 frames (descartar en el análisis)",
    ]

    f = open(out_csv, "w", newline="")
    for line in meta:
        f.write(line + "\n")
    writer = csv.writer(f)
    writer.writerow(CSV_HEADER)

    cached_box_depths = np.array([])
    last_depth_frame = None
    frame_id = 0
    loop_n = 0
    n_depth = 0
    t_run0 = time.perf_counter()

    try:
        while True:
            if args.max_frames and frame_id >= args.max_frames:
                break
            if args.seconds and (time.perf_counter() - t_run0) >= args.seconds:
                break

            # --- Captura ---
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                if args.loop:
                    cap.release()
                    cap = cv2.VideoCapture(str(video))
                    loop_n += 1
                    continue
                break
            t1 = time.perf_counter()

            frame_id += 1
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # --- Detección (YOLO) ---
            yolo_results = yolo_model.predict(
                frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, verbose=False
            )
            t2 = time.perf_counter()

            detections = yolo_results[0].boxes if yolo_results else []
            n_det = len(detections)

            # --- Profundidad (Lite-Mono, cada N frames) ---
            compute_depth = (
                frame_id % args.depth_every == 0
                and depth_model[0] is not None
                and n_det > 0
            )

            if compute_depth:
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass

                encoder, decoder = depth_model
                boxes = [det.xyxy[0].cpu().numpy() for det in detections]
                box_depths = estimate_depth_onnx_boxes(
                    encoder, decoder, frame_rgb, boxes, height, width
                )
                cached_box_depths = box_depths
                last_depth_frame = frame_id
                n_depth += 1
                corrio = 1
            else:
                corrio = 0
                if len(cached_box_depths) != n_det:
                    cached_box_depths = np.array([])
            t3 = time.perf_counter()

            # --- Fusión / visualización ---
            draw_boxes_and_distance(frame, detections, cached_box_depths)
            t4 = time.perf_counter()

            edad = (frame_id - last_depth_frame) if last_depth_frame is not None else ""

            writer.writerow([
                frame_id,
                round((t1 - t0) * 1e3, 3),
                round((t2 - t1) * 1e3, 3),
                round((t3 - t2) * 1e3, 3),
                round((t4 - t3) * 1e3, 3),
                round((t4 - t0) * 1e3, 3),
                corrio,
                edad,
                round(t0 - t_run0, 6),
                n_det,
                loop_n,
            ])
            if frame_id % 100 == 0:
                f.flush()
                elapsed = time.perf_counter() - t_run0
                print(f"  frame {frame_id} | {elapsed:.0f}s | "
                      f"{frame_id / max(elapsed, 1e-9):.1f} FPS inst.", end="\r")

    except KeyboardInterrupt:
        print("\n[INFO] Interrumpido por el usuario; cerrando CSV...")
    finally:
        f.close()
        cap.release()

    elapsed = time.perf_counter() - t_run0
    print(f"\n{'=' * 55}")
    print(f"[OK] Frames registrados: {frame_id} "
          f"({n_depth} con profundidad, {100 * n_depth / max(frame_id, 1):.1f}%)")
    print(f"[OK] Duración: {elapsed:.1f}s | "
          f"FPS medio global (con warmup): {frame_id / max(elapsed, 1e-9):.2f}")
    print(f"[OK] CSV: {out_csv}")
    print("[SIGUIENTE PASO]")
    print(f"  python3 {SCRIPT_DIR / 'B1_analyze_latency.py'} {out_csv}")
    print(f"  python3 {SCRIPT_DIR / 'B2_analyze_staleness.py'} {out_csv}")
    print("  (el análisis descarta solo los primeros 200 frames: --warmup 200)")


if __name__ == "__main__":
    main()
