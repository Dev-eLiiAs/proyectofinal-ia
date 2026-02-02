from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
import random

BASE_DIR = Path(__file__).resolve().parent.parent

# Rutas
MODEL_PATH = BASE_DIR / "models" / "reef_detector" / "weights" / "best.pt"
VAL_IMAGES_DIR = BASE_DIR / "data" / "processed" / "images" / "val"
OUTPUT_DIR = BASE_DIR / "reports" / "figures"


def predict_until_found():
    # Verificación de seguridad
    if not MODEL_PATH.exists():
        print("ERROR DE RUTA.")
        print(f"El script está buscando en: {MODEL_PATH}")
        print(f"Pero tu archivo 'predict_model.py' está en: {Path(__file__)}")
        print("-> Asegúrate de que BASE_DIR apunta a la carpeta 'PythonProject'")
        return

    print("Cargando tu IA...")
    try:
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"Error cargando YOLO: {e}")
        return

    images = list(VAL_IMAGES_DIR.glob("*.jpg"))
    if not images:
        print(f"No hay imágenes en {VAL_IMAGES_DIR}")
        return

    print("Buscando una detección interesante...")

    intentos = 0
    while True:
        intentos += 1
        selected_img = random.choice(images)

        # Bajamos la confianza al 10% (0.10) para asegurar que encuentre algo rápido
        results = model.predict(selected_img, conf=0.10, verbose=False)
        result = results[0]

        if len(result.boxes) > 0:
            print(f"¡EUREKA! Detección encontrada en el intento #{intentos}")
            print(f" Imagen: {selected_img.name}")

            img_with_boxes = result.plot()
            img_rgb = cv2.cvtColor(img_with_boxes, cv2.COLOR_BGR2RGB)

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            save_path = OUTPUT_DIR / "resultado_exitoso.jpg"

            plt.figure(figsize=(12, 8))
            plt.imshow(img_rgb)
            plt.axis('off')
            plt.title(f"IA Detectando Plaga COTS (Intento {intentos})")
            plt.savefig(save_path)
            print(f"Imagen guardada en: {save_path}")
            plt.show()
            break
        else:
            print(".", end="", flush=True)


if __name__ == "__main__":
    predict_until_found()