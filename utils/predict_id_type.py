import tensorflow as tf
import numpy as np
import cv2
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import IMAGE_SIZE, CLASS_NAMES, MODELS_DIR

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    img = cv2.resize(img, IMAGE_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    return np.expand_dims(img, axis=0)

def predict_id_type(image_path, model_path=None):
    if model_path is None:
        model_path = os.path.join(MODELS_DIR, 'best_fraud_detector')
    model = tf.keras.models.load_model(model_path)
    img = preprocess_image(image_path)
    preds = model.predict(img)
    class_idx = np.argmax(preds, axis=1)[0]
    class_name = CLASS_NAMES[class_idx]
    confidence = float(np.max(preds))
    return class_name, confidence

if __name__ == "__main__":
    # Camera capture
    cam = cv2.VideoCapture(0)
    print("Press SPACE to capture image, ESC to exit.")
    while True:
        ret, frame = cam.read()
        if not ret:
            print("Failed to grab frame")
            break
        cv2.imshow("Camera", frame)
        k = cv2.waitKey(1)
        if k%256 == 27:  # ESC pressed
            print("Escape hit, closing...")
            break
        elif k%256 == 32:  # SPACE pressed
            img_path = "captured_image.jpg"
            cv2.imwrite(img_path, frame)
            print(f"Image captured and saved to {img_path}")
            cam.release()
            cv2.destroyAllWindows()
            label, conf = predict_id_type(img_path)
            print(f"Prediction: {label} (confidence: {conf:.2f})")
            break
    cam.release()
    cv2.destroyAllWindows()
