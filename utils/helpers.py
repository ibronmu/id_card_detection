import os
import numpy as np
from PIL import Image
import cv2
from config import ALLOWED_EXTENSIONS

def allowed_file(filename):
    """
    Check if file extension is allowed
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image, target_size=(224, 224)):
    """
    Preprocess image for model prediction
    """
    # Convert PIL Image to numpy array if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # Resize
    image = cv2.resize(image, target_size)
    
    # Convert BGR to RGB if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Normalize
    image = image / 255.0
    
    # Add batch dimension
    image = np.expand_dims(image, axis=0)
    
    return image

def get_class_name(class_index):
    """
    Get class name from index
    """
    from config import CLASS_NAMES
    if class_index < len(CLASS_NAMES):
        return CLASS_NAMES[class_index]
    return "Unknown"