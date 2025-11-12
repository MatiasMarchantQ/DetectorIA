# Microservicio de Detección de Daños en Vehículos

API REST para detectar daños en vehículos usando el modelo Florence-2 de Microsoft.

## Características

- Detección de daños en vehículos (abolladuras, rayones, grietas, etc.)
- Soporte para procesamiento individual y por lotes
- Optimizado para Apple Silicon (MPS)
- Respuestas en español
- Validación de archivos de imagen

## Requisitos

- Python 3.9+
- Apple Silicon (M2) con macOS o sistema compatible
- Al menos 16GB de RAM recomendado para el modelo Florence-2

## Instalación

1. Clona o crea la estructura del proyecto
2. Crea un entorno virtual:

```bash
python -m venv venv
source venv/bin/activate  # En macOS/Linux
# o
source venv/Scripts/activate  # En Windows
```

3. Instala las dependencias:

```bash
pip install -r requirements.txt
```

4. Instala PyTorch con soporte para MPS (Apple Silicon):

```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cpu
```

Para Apple Silicon MPS:
```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cpu
```

## Cómo ejecutar el servidor

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

El servidor se iniciará en `http://localhost:8000`

## Endpoints

### GET /health
Verifica el estado del servicio

**Respuesta:**
```json
{
  "status": "healthy",
  "service": "Vehicle Damage Detection API"
}
```

### POST /api/v1/detect-damage
Detecta daños en una imagen de vehículo

**Parámetros:**
- `image`: Archivo de imagen (JPEG, PNG, WebP, TIFF, BMP)

**Respuesta:**
```json
{
  "tiene_danos": true,
  "descripcion_completa": "Descripción detallada de la imagen...",
  "danos_detectados": ["abolladura", "rayón"],
  "severidad_estimada": "moderado",
  "objetos_detectados": ["puerta", "parachoques", "rueda"]
}
```

### POST /api/v1/detect-damage-batch
Detecta daños en múltiples imágenes de vehículos (máximo 10)

**Parámetros:**
- `images`: Archivos de imagen (hasta 10)

**Respuesta:**
```json
{
  "results": [
    {
      "index": 0,
      "filename": "image1.jpg",
      "damage_info": {
        "tiene_danos": true,
        "descripcion_completa": "...",
        "danos_detectados": ["abolladura"],
        "severidad_estimada": "leve",
        "objetos_detectados": ["..."]
      }
    }
  ]
}
```

## Ejemplo de uso desde frontend

### Con fetch:

```javascript
const detectDamage = async (imageFile) => {
  const formData = new FormData();
  formData.append('image', imageFile);

  try {
    const response = await fetch('http://localhost:8000/api/v1/detect-damage', {
      method: 'POST',
      body: formData,
    });

    const result = await response.json();
    console.log(result);
  } catch (error) {
    console.error('Error:', error);
  }
};
```

### Con axios:

```javascript
import axios from 'axios';

const detectDamage = async (imageFile) => {
  const formData = new FormData();
  formData.append('image', imageFile);

  try {
    const response = await axios.post('http://localhost:8000/api/v1/detect-damage', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });

    console.log(response.data);
  } catch (error) {
    console.error('Error:', error);
  }
};
```

## Estructura del proyecto

```
deteccionIA/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── models/
│   ├── routes/
│   │   └── damage_detection.py
│   ├── services/
│   │   ├── model_loader.py
│   │   └── damage_detection.py
│   └── utils/
├── requirements.txt
└── README.md
```

## Consideraciones

- El modelo Florence-2 se carga una sola vez al iniciar el servidor
- Se recomienda al menos 16GB de RAM para procesamiento eficiente
- El primer procesamiento puede tardar más tiempo debido a la carga inicial del modelo
- Todas las imágenes se convierten a RGB antes del procesamiento
- El tamaño máximo de archivo es de 10MB por imagen