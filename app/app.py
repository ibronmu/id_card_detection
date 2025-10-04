import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import tensorflow as tf
from utils.feature_comparison import IDComparator
from config import REFERENCE_ORIGINAL, REFERENCE_FAKE, MODELS_DIR, CLASS_NAMES

app = Flask(__name__)

# Load model and comparator
try:
    model_path = os.path.join(MODELS_DIR, 'best_fraud_detector')
    if os.path.exists(model_path):
        fraud_model = tf.keras.models.load_model(model_path)
        comparator = IDComparator(REFERENCE_ORIGINAL, REFERENCE_FAKE)
        print("✅ Model and comparator loaded successfully")
    else:
        print("❌ Model file not found. Please train the model first.")
        fraud_model = None
        comparator = None
except Exception as e:
    print(f"❌ Error loading model: {e}")
    fraud_model = None
    comparator = None

@app.route('/')
def index():
    return render_template('index.html', class_names=CLASS_NAMES)

@app.route('/analyze', methods=['POST'])
def analyze_id():
    if fraud_model is None or comparator is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'})
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    try:
        # Read image
        image_bytes = file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Could not read image file'})
        
        # Model prediction
        model_input = cv2.resize(image, (224, 224))
        model_input = model_input / 255.0
        model_input = np.expand_dims(model_input, axis=0)
        
        prediction = fraud_model.predict(model_input, verbose=0)
        is_fake_prob = prediction[0][1]  # Probability it's fake
        
        # 3-class model output
        class_idx = int(np.argmax(prediction, axis=1)[0])
        class_name = CLASS_NAMES[class_idx]
        confidence = float(np.max(prediction))

        # Feature analysis (optional, keep for extra info)
        features = comparator.analyze_security_features(image)
        fraud_score = comparator.calculate_fraud_score(features)

        result = {
            'verdict': class_name,
            'confidence': confidence,
            'feature_analysis': {
                'similarity_to_original': float(features['similarity_original']),
                'similarity_to_fake': float(features['similarity_fake']),
                'edge_sharpness': float(features['edge_sharpness']),
                'print_quality': float(features['print_quality']),
                'color_consistency': float(features['color_consistency'])
            },
            'fraud_score': float(fraud_score)
        }
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Error processing image: {str(e)}'})

@app.route('/health')
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': fraud_model is not None,
        'comparator_loaded': comparator is not None,
        'classes': CLASS_NAMES
    })

if __name__ == '__main__':
    app.run(debug=True)