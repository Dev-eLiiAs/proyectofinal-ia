import pandas as pd
import shutil
import ast
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import cv2

# Rutas
BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Crear estructura de carpetas YOLO
IMG_DIR = PROCESSED_DIR / "images"
LABEL_DIR = PROCESSED_DIR / "labels"


def setup_directories():
    # Reiniciamos la carpeta processed para no mezclar cosas si lo ejecutas varias veces
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)

    (IMG_DIR / "train").mkdir(parents=True, exist_ok=True)
    (IMG_DIR / "val").mkdir(parents=True, exist_ok=True)
    (LABEL_DIR / "train").mkdir(parents=True, exist_ok=True)
    (LABEL_DIR / "val").mkdir(parents=True, exist_ok=True)


def convert_to_yolo_bbox(bbox, w_img=1280, h_img=720):
    # YOLO quiere: x_center, y_center, width, height (todo normalizado de 0 a 1)
    x, y, w, h = bbox['x'], bbox['y'], bbox['width'], bbox['height']

    x_c = (x + w / 2) / w_img
    y_c = (y + h / 2) / h_img
    w_n = w / w_img
    h_n = h / h_img

    return f"0 {x_c:.6f} {y_c:.6f} {w_n:.6f} {h_n:.6f}"


def process_data():
    print("Iniciando conversión de datos para YOLO...")
    setup_directories()

    # 1. Cargar CSV
    df = pd.read_csv(RAW_DIR / "train.csv")

    # 2. Filtrar solo imágenes con estrellas (para un entrenamiento eficiente)
    df_clean = df[df.annotations != '[]'].copy()
    print(f"Total de imágenes con estrellas encontradas: {len(df_clean)}")

    # 3. Dividir en Entrenamiento (80%) y Validación (20%)
    train_df, val_df = train_test_split(df_clean, test_size=0.2, random_state=42)

    # Función auxiliar para procesar cada grupo
    def save_subset(subset_df, split_name):
        print(f"Procesando conjunto de {split_name} ({len(subset_df)} imágenes)...")

        for _, row in tqdm(subset_df.iterrows(), total=len(subset_df)):
            video_id = row['video_id']
            frame_id = row['video_frame']
            annotations = ast.literal_eval(row['annotations'])

            # Ruta original
            src_img_path = RAW_DIR / "train_images" / f"video_{video_id}" / f"{frame_id}.jpg"

            if not src_img_path.exists():
                continue

            # Nombre único para el archivo destino
            file_name = f"v{video_id}_{frame_id}"

            # A. Copiar Imagen
            dst_img_path = IMG_DIR / split_name / f"{file_name}.jpg"
            shutil.copy(src_img_path, dst_img_path)

            # B. Crear Archivo de Etiquetas (.txt)
            dst_label_path = LABEL_DIR / split_name / f"{file_name}.txt"

            # Obtenemos dimensiones reales de la imagen
            img = cv2.imread(str(src_img_path))
            h_img, w_img, _ = img.shape

            with open(dst_label_path, 'w') as f:
                for box in annotations:
                    yolo_line = convert_to_yolo_bbox(box, w_img, h_img)
                    f.write(yolo_line + "\n")

    # Ejecutar proceso
    save_subset(train_df, "train")
    save_subset(val_df, "val")

    print("¡Conversión completada! Datos listos en data/processed")


if __name__ == "__main__":
    process_data()