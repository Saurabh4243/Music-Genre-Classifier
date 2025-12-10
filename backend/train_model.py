import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from audio_processor import AudioProcessor
import os

# Genre labels
GENRES = ['Blues', 'Classical', 'Country', 'Electronic', 'Hip-Hop', 
          'Jazz', 'Metal', 'Pop', 'Rock', 'Reggae']

def create_model(input_shape):
    """
    Create CNN model for genre classification
    Architecture: Conv1D -> BatchNorm -> MaxPool -> Dropout -> Dense -> Softmax
    """
    model = models.Sequential([
        # Input layer
        layers.Input(shape=(input_shape,)),
        layers.Reshape((input_shape, 1)),
        
        # First Conv Block
        layers.Conv1D(64, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        
        # Second Conv Block
        layers.Conv1D(128, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        
        # Third Conv Block
        layers.Conv1D(256, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(),
        layers.Dropout(0.4),
        
        # Dense layers
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        
        # Output layer
        layers.Dense(len(GENRES), activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model():
    """
    Train model on synthetic data (for demo)
    In production, replace this with actual GTZAN dataset
    """
    print("="*60)
    print("🎵 MUSIC GENRE CLASSIFIER - MODEL TRAINING")
    print("="*60)
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    
    print("\n📊 Creating synthetic training data...")
    print("   (In production, use real GTZAN dataset)")
    
    # Feature vector size: 38 features
    # - MFCC mean: 13
    # - MFCC std: 13
    # - Chroma: 2 (mean, std)
    # - Spectral Centroid: 2
    # - Spectral Rolloff: 2
    # - ZCR: 2
    # - Tempo: 1
    # - Spectral Bandwidth: 2
    input_shape = 37
    num_samples = 200  # Small dataset for demo
    
    # Generate synthetic data
    print(f"\n🔢 Generating {num_samples} samples with {input_shape} features each...")
    X_train = np.random.randn(num_samples, input_shape)
    y_train = tf.keras.utils.to_categorical(
        np.random.randint(0, len(GENRES), num_samples),
        num_classes=len(GENRES)
    )
    
    print(f"   Training data shape: {X_train.shape}")
    print(f"   Labels shape: {y_train.shape}")
    
    # Create and fit scaler
    print("\n🔧 Creating and fitting feature scaler...")
    processor = AudioProcessor()
    processor.fit_scaler(X_train)
    processor.save_scaler('scaler.pkl')
    
    # Scale training data
    X_train_scaled = processor.scaler.transform(X_train)
    
    # Create model
    print("\n🏗️  Building neural network model...")
    model = create_model(input_shape)
    
    print("\n📋 Model Architecture:")
    model.summary()
    
    # Train model
    print("\n🚀 Training model...")
    print("-"*60)
    
    history = model.fit(
        X_train_scaled, y_train,
        epochs=50,
        batch_size=16,
        validation_split=0.2,
        verbose=1
    )
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETED!")
    print("="*60)
    
    # Display final metrics
    final_loss = history.history['loss'][-1]
    final_acc = history.history['accuracy'][-1]
    final_val_loss = history.history['val_loss'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    
    print(f"\n📊 Final Training Metrics:")
    print(f"   Loss: {final_loss:.4f}")
    print(f"   Accuracy: {final_acc*100:.2f}%")
    print(f"\n📊 Final Validation Metrics:")
    print(f"   Loss: {final_val_loss:.4f}")
    print(f"   Accuracy: {final_val_acc*100:.2f}%")
    
    # Save model
    model_path = 'models/genre_model.h5'
    model.save(model_path)
    print(f"\n💾 Model saved to: {model_path}")
    
    print("\n" + "="*60)
    print("🎉 Setup complete! You can now run the application:")
    print("   python app.py")
    print("="*60)
    
    return model, history

if __name__ == '__main__':
    try:
        model, history = train_model()
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        print("\nPlease make sure all dependencies are installed:")
        print("   pip install -r requirements.txt")