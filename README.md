# 🌊 Detector de Plaga 'Corona de Espinas' (COTS) con IA

Este proyecto desarrolla un **Modelo Productivo** basado en Visión por Computadora para automatizar la detección de la estrella de mar "Corona de Espinas" en la Gran Barrera de Coral, ayudando a reducir la carga de trabajo de los biólogos marinos.

## 🎯 Objetivo
Realizar tareas imposibles para el intelecto humano (revisar millones de frames de video) mediante un modelo predictivo preciso y desplegable en robots submarinos.

## 📂 Estructura del Proyecto
El proyecto sigue la estructura estándar de *Data Science*:
* `data/`: Contiene los datasets crudos y procesados (formato YOLO).
* `models/`: Pesos del modelo entrenado (YOLOv8 Nano).
* `src/`: Código fuente modularizado.
    * `data/`: Scripts de limpieza y transformación.
    * `models/`: Scripts de entrenamiento e inferencia.
    * `visualization/`: Exploración de datos.
* `reports/`: Imágenes generadas y evidencias del funcionamiento.

## 🛠️ Tecnologías
* **Lenguaje:** Python 3.9+
* **Arquitectura:** YOLOv8 (Convolutional Neural Network)
* **Librerías:** Ultralytics, OpenCV, PyTorch, Pandas.

## 🚀 Cómo ejecutar
1. Instalar dependencias:
   `pip install -r requirements.txt`
2. Preparar datos:
   `python src/data/make_yolo_data.py`
3. Entrenar modelo:
   `python src/models/train_model.py`
4. Probar detección (Despliegue):
   `python src/models/predict_model.py`

## 📊 Resultados
El modelo logra detectar estrellas de mar en condiciones de visibilidad submarina variable, demostrando su viabilidad para ser integrado en drones autónomos.