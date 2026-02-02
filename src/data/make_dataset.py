import os
import sys
from pathlib import Path

# Definimos las rutas principales del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"


def main():
    """ Runs data processing scripts to turn raw data from (../raw) into
        cleaned data ready to be analyzed (saved in ../processed).
    """
    print(f" Iniciando configuración del proyecto en: {BASE_DIR}")

    # 1. Verificar estructura de carpetas
    check_folders([DATA_RAW, DATA_PROCESSED])

    # 2. Verificar si existen datos
    # Buscamos archivos comunes del dataset de Kaggle Great Barrier Reef
    if not list(DATA_RAW.glob("*")):
        print(f"️  ATENCIÓN: La carpeta {DATA_RAW} está vacía.")
        print("   -> Por favor, descarga el dataset de Kaggle y colócalo ahí.")
        print("   -> Link: https://www.kaggle.com/c/tensorflow-great-barrier-reef/data")
    else:
        print(f" Datos detectados en {DATA_RAW}. ¡Listo para trabajar!")


def check_folders(folders):
    for folder in folders:
        if not folder.exists():
            print(f" Creando carpeta: {folder}")
            folder.mkdir(parents=True, exist_ok=True)
        else:
            print(f" Carpeta existente: {folder}")


if __name__ == '__main__':
    main()