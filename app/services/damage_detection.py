from PIL import Image
import torch
import re
from app.services.model_loader import get_model
from app.config import DAMAGE_TRANSLATIONS, DAMAGE_KEYWORDS

def process_image_for_damage(image: Image.Image):
    """
    Procesa una imagen para detectar daños usando el modelo Florence-2
    """
    # Asegurar que la imagen esté en modo RGB
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Obtener modelo, procesador y dispositivo
    model, processor, device = get_model()
    
    # Prompts para diferentes tipos de análisis
    prompts = {
        'caption': '<MORE_DETAILED_CAPTION>',
        'detection': '<OD>'  # Object Detection
    }
    
    results = {}
    
    for task_name, prompt in prompts.items():
        inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, torch.float16 if device == "mps" else torch.float32)
        
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                early_stopping=False,
                do_sample=False,
                num_beams=3,
            )
            generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
            parsed_answer = processor.post_process_generation(
                generated_text, 
                task=task_name, 
                image_size=(image.width, image.height)
            )
        
        results[task_name] = parsed_answer
    
    return results


def extract_damage_info(results):
    """
    Extrae información de daños desde los resultados del modelo
    """
    caption_result = results.get('caption', {}).get('<MORE_DETAILED_CAPTION>', '')
    detection_result = results.get('detection', {}).get('<OD>', {})
    
    # Buscar daños en la descripción detallada
    damage_descriptions = []
    has_damage = False
    
    # Buscar palabras clave de daños en la descripción
    for keyword in DAMAGE_KEYWORDS:
        if keyword.lower() in caption_result.lower():
            has_damage = True
            damage_descriptions.append(DAMAGE_TRANSLATIONS[keyword])
    
    # También revisar objetos detectados
    detected_objects = []
    if 'objects' in detection_result:
        for obj in detection_result['objects']:
            label = obj.get('label', '').lower()
            detected_objects.append(label)
            # Verificar si el objeto detectado contiene palabras de daño
            for keyword in DAMAGE_KEYWORDS:
                if keyword in label:
                    has_damage = True
                    damage_descriptions.append(DAMAGE_TRANSLATIONS[keyword])
    
    # Eliminar duplicados
    damage_descriptions = list(set(damage_descriptions))
    detected_objects = list(set(detected_objects))
    
    # Estimar severidad basada en la cantidad y tipo de daños
    severity = 'leve'
    if len(damage_descriptions) >= 3:
        severity = 'grave'
    elif len(damage_descriptions) >= 1:
        severity = 'moderado'
    
    return {
        'tiene_danos': has_damage,
        'descripcion_completa': caption_result,
        'danos_detectados': damage_descriptions,
        'severidad_estimada': severity,
        'objetos_detectados': detected_objects
    }