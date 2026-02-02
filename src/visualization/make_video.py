import cv2
from ultralytics import YOLO
from pathlib import Path
import os
from tqdm import tqdm  # Barra de progreso

# RUTAS (Ajustadas a tu proyecto)
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "models" / "reef_detector" / "weights" / "best.pt"
# Usamos el video_0 que descargaste de Kaggle
SOURCE_IMAGES = BASE_DIR / "data" / "raw" / "train_images" / "video_0"
OUTPUT_VIDEO = BASE_DIR / "reports" / "video_demo.mp4"


def create_video_inference():
    # 1. Cargar Modelo
    print(" Cargando modelo: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    # 2. Obtener imágenes (Ordenadas numéricamente, ¡muy importante!)
    # Los archivos son 0.jpg, 1.jpg... si no ordenamos bien, el video dará saltos.
    images = sorted(list(SOURCE_IMAGES.glob("*.jpg")), key=lambda x: int(x.stem))

    # Para la demo, cogemos solo 300 frames (10 segundos aprox) para no tardar mucho
    # Si quieres todo el video, quita el [:300]
    images = images[1000:1500]  # Cogemos un tramo intermedio donde suele haber estrellas

    if not images:
        print("No encontré imágenes en data/raw/train_images/video_0")
        return

    # 3. Configurar el Video Writer
    first_img = cv2.imread(str(images[0]))
    height, width, _ = first_img.shape
    fps = 15  # Frames por segundo

    # Codec para MP4 en Mac
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, fps, (width, height))

    print(" Generando video en: {OUTPUT_VIDEO}")
    print(" Procesando {len(images)} frames...")

    # 4. Bucle de Inferencia
    for img_path in tqdm(images):
        # Leemos imagen
        frame = cv2.imread(str(img_path))

        # Predecimos (Confianza baja 0.10 para que detecte cosas seguro en el video)
        results = model.predict(frame, conf=0.10, verbose=False)

        # Pintamos las cajas en el frame
        annotated_frame = results[0].plot()

        # Guardamos en el video
        out.write(annotated_frame)

    # 5. Cerrar y guardar
    out.release()
    print("¡Video generado en /reports!")


if __name__ == "__main__":
    create_video_inference()