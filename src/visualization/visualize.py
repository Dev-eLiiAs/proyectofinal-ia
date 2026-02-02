import ast
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Configuración de rutas
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
OUTPUT_FOLDER = BASE_DIR / "reports" / "figures"


def visualize_sample():
    # 1. Cargar el archivo de coordenadas
    csv_path = DATA_RAW / "train.csv"
    if not csv_path.exists():
        print(f"Error: No encuentro {csv_path}")
        return

    print("⏳ Cargando datos...")
    df = pd.read_csv(csv_path)

    # 2. Buscar imágenes que tengan estrellas (quitamos las vacías)
    df_with_stars = df[df['annotations'] != '[]']

    if df_with_stars.empty:
        print("No encontré estrellas en el CSV.")
        return

    # 3. Elegir una imagen al azar
    sample = df_with_stars.sample(1).iloc[0]
    video_id = sample['video_id']
    video_frame = sample['video_frame']
    annotations = ast.literal_eval(sample['annotations'])

    # 4. Cargar la imagen correspondiente
    img_path = DATA_RAW / "train_images" / f"video_{video_id}" / f"{video_frame}.jpg"

    if not img_path.exists():
        print(f"La imagen no existe: {img_path}")
        return

    # 5. Dibujar el recuadro rojo
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convertir color para Matplotlib

    print(f"¡Estrella encontrada! Video {video_id} - Frame {video_frame}")

    for box in annotations:
        x, y, w, h = box['x'], box['y'], box['width'], box['height']
        # Rectángulo rojo, grosor 10 para que se vea bien
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 10)

    # 6. Guardar y mostrar
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    save_path = OUTPUT_FOLDER / "exploracion_estrella.jpg"

    plt.figure(figsize=(12, 8))
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"Detección de Plaga COTS: Video {video_id}")
    plt.savefig(save_path)
    print(f"Imagen guardada en: {save_path}")
    plt.show()


if __name__ == "__main__":
    visualize_sample()