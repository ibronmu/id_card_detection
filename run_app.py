#!/usr/bin/env python3
"""
Script to run the Fraud Detection Flask application
"""
import os
import sys
sys.path.append(os.path.dirname(__file__))

from app.app import app

def check_dependencies():
    """Check if all required dependencies are available"""
    try:
        import tensorflow
        import flask
        import cv2
        import numpy
        print("✅ All dependencies loaded successfully")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        return False

def main():
    print("🔍 School ID Fraud Detection System")
    print("=" * 40)
    
    if not check_dependencies():
        print("Please install required packages: pip install -r requirements.txt")
        return
    
    # Check if model exists
    model_path = 'models/best_fraud_detector.h5'
    if not os.path.exists(model_path):
        print("❌ Model not found. Please run training first:")
        print("   python run_training.py")
        return
    
    print("✅ Model loaded successfully")
    print("🌐 Starting web server...")
    print("📱 Open http://localhost:5000 in your browser")
    print("🛑 Press Ctrl+C to stop the server")
    print("-" * 40)
    
    try:
        app.run(debug=True, host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"❌ Server error: {e}")

if __name__ == "__main__":
    main()