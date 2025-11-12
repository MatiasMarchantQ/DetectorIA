"""
Script de ejemplo para probar la API de detección de daños en vehículos
"""

import requests
import json

# URL base de la API
BASE_URL = "http://localhost:8000"

def test_health():
    """Prueba el endpoint de salud"""
    print("Probando endpoint /health...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Estado: {response.status_code}")
    print(f"Respuesta: {response.json()}\n")

def test_single_image(image_path):
    """Prueba el endpoint de detección de daños con una sola imagen"""
    print(f"Probando detección de daños con imagen: {image_path}")
    
    with open(image_path, 'rb') as image_file:
        files = {'image': image_file}
        response = requests.post(f"{BASE_URL}/api/v1/detect-damage", files=files)
    
    print(f"Estado: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print("Resultado:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Error: {response.text}")
    print()

def test_batch_images(image_paths):
    """Prueba el endpoint de detección de daños con múltiples imágenes"""
    print(f"Probando detección de daños con imágenes por lotes: {image_paths}")
    
    files = []
    for path in image_paths:
        files.append(('images', open(path, 'rb')))
    
    try:
        response = requests.post(f"{BASE_URL}/api/v1/detect-damage-batch", files=files)
        print(f"Estado: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print("Resultado:")
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(f"Error: {response.text}")
    finally:
        # Cerrar los archivos
        for file_tuple in files:
            file_tuple[1].close()
    
    print()

def main():
    print("Script de ejemplo para probar la API de detección de daños en vehículos\n")
    
    # Probar el endpoint de salud
    test_health()
    
    # NOTA: Descomenta las siguientes líneas cuando tengas imágenes de prueba
    # test_single_image("ruta/a/tu/imagen.jpg")
    # test_batch_images(["ruta/a/imagen1.jpg", "ruta/a/imagen2.jpg"])

if __name__ == "__main__":
    main()