from ultralytics import YOLO
from pathlib import Path
import yaml

# 1. Configuración de Rutas Absolutas (Vital para que no falle en Mac)
BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
YAML_PATH = PROCESSED_DIR / "data.yaml"
MODELS_DIR = BASE_DIR / "models"


def create_yaml_config():
    """Genera el archivo data.yaml que necesita YOLO para saber dónde están los datos."""
    data_config = {
        'path': str(PROCESSED_DIR),  # Ruta base absoluta de los datos
        'train': 'images/train',  # Subcarpeta de entrenamiento
        'val': 'images/val',  # Subcarpeta de validación
        'names': {0: 'cots'}  # Nombre de la clase (Crown of Thorns Starfish)
    }

    with open(YAML_PATH, 'w') as f:
        yaml.dump(data_config, f)

    print(f"Archivo de configuración creado en: {YAML_PATH}")


def train_yolo():
    # Paso A: Crear el archivo de configuración
    create_yaml_config()

    # Paso B: Cargar el modelo
    # Usamos 'yolov8n.pt' (Nano). Es el más rápido y ligero.
    # Ideal para prototipar en portátiles.
    print("Cargando modelo YOLOv8 Nano (Pre-entrenado)...")
    model = YOLO('yolov8n.pt')

    # Paso C: Entrenar
    print("Iniciando entrenamiento... (Ve a por un café ☕)")
    # Hiperparámetros clave para el "Caso Práctico":
    model.train(
        data=str(YAML_PATH),  # El archivo que acabamos de crear
        epochs=5,  # POCAS épocas para probar rápido (luego puedes poner 50)
        imgsz=640,  # Tamaño de la imagen
        batch=8,  # Reducido para no saturar la memoria de tu Mac
        project=str(MODELS_DIR),  # Dónde guardar el resultado
        name='reef_detector',  # Nombre de la carpeta del experimento
        exist_ok=True,  # Sobrescribir si ya existe
        pretrained=True,  # Transfer Learning (Aprovechar conocimiento previo)
        optimizer='auto'  # Optimización automática
    )

    print(f"¡Entrenamiento finalizado! Modelo guardado en: {MODELS_DIR}/reef_detector")


if __name__ == '__main__':
    train_yolo()