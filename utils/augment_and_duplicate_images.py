import os
import cv2
import numpy as np
import shutil
from imgaug import augmenters as iaa

# Directories
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
raw_dir = os.path.join(base_dir, 'data', 'raw')

# Augmentation sequence
seq = iaa.Sequential([
    iaa.Fliplr(0.5),
    iaa.Affine(rotate=(-15, 15)),
    iaa.GaussianBlur(sigma=(0, 1.0)),
    iaa.AdditiveGaussianNoise(scale=(0, 0.05*255)),
    iaa.Multiply((0.8, 1.2)),
    iaa.LinearContrast((0.75, 1.5)),
])

# Number of augmentations per image
num_aug = 5

for class_name in os.listdir(raw_dir):
    class_path = os.path.join(raw_dir, class_name)
    if not os.path.isdir(class_path):
        continue
    image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    for img_file in image_files:
        img_path = os.path.join(class_path, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue
        for i in range(num_aug):
            aug_img = seq(image=img)
            aug_filename = os.path.join(class_path, f"{os.path.splitext(img_file)[0]}_aug{i+1}.jpg")
            cv2.imwrite(aug_filename, aug_img)
        # Simple duplication (copy)
        dup_filename = os.path.join(class_path, f"{os.path.splitext(img_file)[0]}_copy.jpg")
        shutil.copyfile(img_path, dup_filename)
print("✅ Augmentation and duplication complete.")
