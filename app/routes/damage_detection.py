from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
import io
from PIL import Image
import tempfile
import os

router = APIRouter()

def validate_image_file(file: UploadFile) -> None:
    """Valida que el archivo subido sea una imagen válida"""
    # Verificar el tipo MIME
    valid_mime_types = [
        "image/jpeg", "image/jpg", "image/png", 
        "image/webp", "image/tiff", "image/bmp"
    ]
    
    if file.content_type not in valid_mime_types:
        raise HTTPException(
            status_code=400, 
            detail=f"Tipo de archivo no soportado: {file.content_type}. Tipos soportados: JPEG, PNG, WebP, TIFF, BMP"
        )
    
    # Verificar tamaño del archivo (máximo 10MB)
    if file.size and file.size > 10 * 1024 * 1024:  # 10MB
        raise HTTPException(
            status_code=413, 
            detail="El archivo es demasiado grande. Máximo permitido: 10MB"
        )


@router.post("/detect-damage")
async def detect_damage(image: UploadFile = File(...)):
    """
    Endpoint para detectar daños en una imagen de vehículo
    """
    from app.main import analyze_image
    
    try:
        # Validar el archivo
        validate_image_file(image)
        
        # Leer y procesar la imagen
        contents = await image.read()
        
        # Crear imagen desde bytes
        img = Image.open(io.BytesIO(contents))
        
        # Asegurar modo RGB
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Analizar imagen para detección de daños
        damage_info = analyze_image(img)
        
        return damage_info
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Error al procesar la imagen: {str(e)}"
        )
    finally:
        # Asegurarse de cerrar el archivo
        if hasattr(image, 'file') and image.file:
            await image.close()


@router.post("/detect-damage-batch")
async def detect_damage_batch(images: List[UploadFile] = File(...)):
    """
    Endpoint para detectar daños en múltiples imágenes de vehículos (máximo 5)
    """
    from app.main import analyze_image
    
    # Validar cantidad de imágenes
    if len(images) > 5:
        raise HTTPException(
            status_code=400, 
            detail="Máximo 5 imágenes permitidas por solicitud"
        )
    
    results = []
    
    for i, image in enumerate(images):
        try:
            # Validar cada imagen
            validate_image_file(image)
            
            # Leer y procesar la imagen
            contents = await image.read()
            
            # Crear imagen desde bytes
            img = Image.open(io.BytesIO(contents))
            
            # Asegurar modo RGB
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Analizar imagen para detección de daños
            damage_info = analyze_image(img)
            
            results.append({
                "index": i,
                "filename": image.filename,
                "damage_info": damage_info
            })
            
        except HTTPException:
            raise
        except Exception as e:
            results.append({
                "index": i,
                "filename": image.filename,
                "error": f"Error al procesar la imagen: {str(e)}"
            })
        finally:
            # Asegurarse de cerrar el archivo
            if hasattr(image, 'file') and image.file:
                await image.close()
    
    return {"results": results}