from transformers import AutoProcessor, AutoModelForCausalLM
import torch
import os

# Variables globales para el modelo y el procesador
model = None
processor = None
device = None

def load_model():
    global model, processor, device
    
    # Configurar dispositivo (MPS para Apple Silicon o CPU)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Usando dispositivo: {device}")
    
    # ID del modelo Florence-2
    MODEL_ID = "microsoft/Florence-2-base"
    
    # Cargar el modelo y el procesador
    print("Cargando modelo Florence-2-base...")
    
    # Configurar entorno para evitar el uso de flash-attn
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
    
    # Cargar con configuraciones específicas para macOS
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        torch_dtype=torch.float16 if device == "mps" else torch.float32,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        # Especificar manualmente la implementación de atención
        _attn_implementation="eager"
    )
    
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    
    model.to(device)
    model.eval()
    print("Modelo Florence-2-base cargado exitosamente")

def get_model():
    global model, processor, device
    if model is None or processor is None:
        load_model()
    return model, processor, device
