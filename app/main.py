from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
import io
import torch
from typing import Dict, List
import uvicorn
import json
import tempfile
import os
import base64

app = FastAPI(
    title="Microservicio de Detección de Daños en Vehículos",
    description="API para detección de daños en vehículos usando Qwen2-VL",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Cargando Qwen2-VL...")
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="mps" if torch.backends.mps.is_available() else "cpu"
)

processor = AutoProcessor.from_pretrained(MODEL_ID)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Modelo Qwen2-VL cargado en: {device}")


def analyze_image(image: Image.Image) -> Dict:
    """Analiza la imagen con Qwen2-VL para detectar daños"""
    
    # Crear archivo temporal para procesar la imagen
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
        temp_path = temp_file.name
        image.save(temp_path, format='JPEG')
    
    try:
        # Prompt específico para detección de daños en español
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": temp_path,
                    },
                    {
                        "type": "text", 
                        "text": """Analiza esta imagen de un vehículo y responde en formato JSON:
{
  "tiene_danos": true/false,
  "danos_detectados": ["tipo de daño (ej: abolladura, rayón, grieta)"],
  "descripcion_general": "breve descripción del estado del vehículo",
  "severidad_estimada": "leve/moderado/grave"
}
Solo incluye daños reales, no especulaciones."""
                    }
                ],
            }
        ]
        
        # Preparar inputs
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(device)
        
        # Generar respuesta
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=512,      # Reducido significativamente para mayor velocidad
                do_sample=False,         # Para respuestas consistentes
                pad_token_id=processor.tokenizer.eos_token_id  # Evitar warnings
            )
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] 
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]
        
        # Parsear JSON de la respuesta
        try:
            # Extraer JSON del texto
            json_start = output_text.find('{')
            json_end = output_text.rfind('}') + 1
            if json_start != -1 and json_end != 0:
                json_str = output_text[json_start:json_end]
                result = json.loads(json_str)
            else:
                # Fallback si no genera JSON
                result = {
                    "tiene_danos": "damage" in output_text.lower() or "daño" in output_text.lower(),
                    "descripcion_completa": output_text,
                    "danos_detectados": [],
                    "severidad_estimada": "desconocida",
                    "objetos_detectados": []
                }
        except json.JSONDecodeError:
            result = {
                "tiene_danos": "damage" in output_text.lower() or "daño" in output_text.lower(),
                "descripcion_completa": output_text,
                "danos_detectados": [],
                "severidad_estimada": "desconocida",
                "objetos_detectados": []
            }
        
        return result
        
    finally:
        # Asegurarse de eliminar el archivo temporal
        if os.path.exists(temp_path):
            os.remove(temp_path)


def bytes_to_image(image_data):
    """Convierte base64 a objeto PIL Image"""
    try:
        # Si es un string con formato data URL, extraer la parte base64
        if isinstance(image_data, str):
            if image_data.startswith('data:image'):
                # Remover el prefijo data URL si existe
                header, encoded = image_data.split(',', 1)
                image_bytes = base64.b64decode(encoded)
            else:
                # Asumir que es solo la cadena base64
                image_bytes = base64.b64decode(image_data)
            return Image.open(io.BytesIO(image_bytes))
        else:
            raise HTTPException(status_code=400, detail="La imagen debe ser una cadena base64")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error al procesar la imagen: {str(e)}")


@app.get("/")
async def root():
    return {
        "status": "ok",
        "service": "Vehicle Damage Detection API",
        "model": "Qwen/Qwen2-VL-2B-Instruct",
        "device": device
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": device
    }


@app.post("/api/v1/detect-damage")
async def detect_damage(
    file: UploadFile = File(None),  # Para uploads normales
    image_data: str = Form(None)    # Para base64
):
    """Detecta daños en una imagen de vehículo con Qwen2-VL"""
    
    image = None
    
    if file is not None and file.filename is not None:
        # Manejar archivo subido
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")
        
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    elif image_data is not None:
        # Manejar base64
        image = bytes_to_image(image_data)
    else:
        raise HTTPException(status_code=400, detail="Debe proporcionar una imagen como archivo o en base64")
    
    # Asegurar modo RGB
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    try:
        result = analyze_image(image)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error procesando imagen: {str(e)}")


@app.post("/api/v1/detect-damage-batch")
async def detect_damage_batch(files: List[UploadFile] = File(None), image_data_list: str = Form(None)):
    """Detecta daños en múltiples imágenes - base64 o archivos"""
    
    results = []
    
    # Manejar base64 si se proporciona
    if image_data_list:
        try:
            image_data_list = json.loads(image_data_list)
            for i, image_data in enumerate(image_data_list):
                try:
                    image = bytes_to_image(image_data)
                    if image.mode != 'RGB':
                        image = image.convert('RGB')
                    
                    result = analyze_image(image)
                    results.append({
                        "index": i,
                        "type": "base64",
                        "damage_info": result
                    })
                except Exception as e:
                    results.append({
                        "index": i,
                        "type": "base64",
                        "error": str(e)
                    })
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="image_data_list debe ser un JSON válido")
    
    # Manejar archivos subidos
    if files:
        if len(files) > 5:  # Reducido a 5 por ser más pesado
            raise HTTPException(status_code=400, detail="Máximo 5 imágenes por petición")
        
        for i, file in enumerate(files):
            if not file.content_type.startswith('image/'):
                results.append({
                    "filename": file.filename,
                    "success": False,
                    "error": "No es una imagen válida"
                })
                continue
            
            try:
                contents = await file.read()
                image = Image.open(io.BytesIO(contents))
                
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                
                result = analyze_image(image)
                
                results.append({
                    "index": i,
                    "filename": file.filename,
                    "type": "file",
                    "damage_info": result
                })
            except Exception as e:
                results.append({
                    "index": i,
                    "filename": file.filename,
                    "type": "file",
                    "error": str(e)
                })
    
    return {
        "success": True,
        "total_processed": len(results),
        "results": results
    }


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )