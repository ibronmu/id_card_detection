import cv2
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import IMAGE_SIZE, RAW_DATA_DIR

# Directory to save 'none' images
none_dir = os.path.join(RAW_DATA_DIR, 'none')
os.makedirs(none_dir, exist_ok=True)

# Number of blank images to generate
num_images = 10

for i in range(num_images):
    # Create a blank (white) image
    blank_img = np.ones((IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.uint8) * 255
    # Optionally, you can vary the color or add slight noise for diversity
    filename = os.path.join(none_dir, f'blank_{i+1}.jpg')
    cv2.imwrite(filename, blank_img)

print(f"✅ Generated {num_images} blank images in {none_dir}")
