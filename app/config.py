# Configuración del modelo Florence-2

# Parámetros para la generación de texto
GENERATION_PARAMS = {
    "max_new_tokens": 1024,
    "early_stopping": False,
    "do_sample": False,
    "num_beams": 3,
}

# Palabras clave de daños y sus traducciones
DAMAGE_KEYWORDS = [
    'dent',      # abolladura
    'scratch',   # rayón
    'crack',     # grieta
    'broken',    # roto
    'damage',    # daño
    'rust',      # óxido
    'bent',      # doblado
    'missing',   # faltante
    'torn',      # rasgado
    'stain'      # mancha
]

DAMAGE_TRANSLATIONS = {
    'dent': 'abolladura',
    'scratch': 'rayón',
    'crack': 'grieta',
    'broken': 'roto',
    'damage': 'daño',
    'rust': 'óxido',
    'bent': 'doblado',
    'missing': 'faltante',
    'torn': 'rasgado',
    'stain': 'mancha'
}

# Tipos de archivos de imagen soportados
SUPPORTED_IMAGE_TYPES = [
    "image/jpeg", 
    "image/jpg", 
    "image/png", 
    "image/webp", 
    "image/tiff", 
    "image/bmp"
]

# Tamaño máximo de archivo (10MB)
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

# Límite de imágenes por lote
BATCH_LIMIT = 10