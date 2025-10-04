import tensorflow as tf
from training.fraud_model import create_fraud_detection_model
from training.data_preprocessing import load_and_preprocess_images, create_data_generator
from config import MODELS_DIR, BATCH_SIZE, EPOCHS, CLASS_NAMES
from sklearn.model_selection import train_test_split
import os

def train_fraud_detector():
    """
    Train the fraud detection model with enhanced data augmentation
    """
    # Load data
    X, y = load_and_preprocess_images()
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Enhanced data augmentation
    datagen = create_data_generator()
    
    # Create model
    model = create_fraud_detection_model()
    
    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks for fraud detection
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5
        )
    ]
    
    # Train
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )

    # Save model manually in Keras format
    model.save(os.path.join(MODELS_DIR, 'best_fraud_detector'))

    # Evaluate on test set
    print("Evaluating on test set...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")

    return model, history

if __name__ == "__main__":
    train_fraud_detector()