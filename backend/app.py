from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from audio_processor import AudioProcessor
import os
from werkzeug.utils import secure_filename
import tempfile
import pickle

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
ALLOWED_EXTENSIONS = {'mp3', 'wav', 'flac', 'ogg', 'm4a'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs('models', exist_ok=True)

# Genre labels (must match training)
GENRES = ['Blues', 'Classical', 'Country', 'Electronic', 'Hip-Hop',
          'Jazz', 'Metal', 'Pop', 'Rock', 'Reggae']

# Initialize components
processor = AudioProcessor()

# Load model
model = None
try:
    if os.path.exists('models/genre_model.h5'):
        model = tf.keras.models.load_model('models/genre_model.h5')
        print("✓ Model loaded successfully")
    else:
        print("⚠ Model not found. Run: python train_model.py")
except Exception as e:
    print(f"⚠ Error loading model: {e}")

# Load scaler
try:
    if os.path.exists('scaler.pkl'):
        with open('scaler.pkl', 'rb') as f:
            processor.scaler = pickle.load(f)
        print("✓ Scaler loaded successfully")
    else:
        print("⚠ Scaler not found. Run: python train_model.py")
except Exception as e:
    print(f"⚠ Error loading scaler: {e}")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return app.send_static_file('index.html')

@app.route('/api/classify', methods=['POST'])
def classify_genre():
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({
                'error': 'Model not loaded. Please train the model first by running: python train_model.py'
            }), 500
        
        # Check if file was uploaded
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        audio_file = request.files['audio']
        
        if audio_file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(audio_file.filename):
            return jsonify({
                'error': 'Invalid file format. Supported: MP3, WAV, FLAC, OGG, M4A'
            }), 400
        
        # Save temporary file
        file_ext = audio_file.filename.rsplit('.', 1)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}") as tmp:
            audio_file.save(tmp.name)
            temp_path = tmp.name
        
        try:
            # Extract features
            print(f"Processing: {audio_file.filename}")
            features = processor.extract_features(temp_path)
            
            # Scale features
            scaled_features = processor.scale_features(features)
            
            # Make prediction
            prediction = model.predict(scaled_features, verbose=0)
            
            # Get results
            probabilities = prediction[0]
            predicted_idx = np.argmax(probabilities)
            predicted_genre = GENRES[predicted_idx]
            confidence = float(probabilities[predicted_idx]) * 100
            
            # Create genre distribution (sorted)
            genre_dist = {
                GENRES[i]: round(float(probabilities[i]) * 100, 2)
                for i in range(len(GENRES))
            }
            
            sorted_genres = dict(sorted(
                genre_dist.items(),
                key=lambda x: x[1],
                reverse=True
            ))
            
            print(f"✓ Predicted: {predicted_genre} ({confidence:.2f}%)")
            
            return jsonify({
                'status': 'success',
                'predicted_genre': predicted_genre,
                'confidence': round(confidence, 2),
                'genre_distribution': sorted_genres,
                'filename': audio_file.filename
            })
        
        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return jsonify({'error': f'Error processing audio: {str(e)}'}), 500

@app.route('/api/genres', methods=['GET'])
def get_genres():
    """Get list of supported genres"""
    return jsonify({'genres': GENRES})

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': processor.scaler is not None
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🎵 MUSIC GENRE CLASSIFIER SERVER")
    print("="*60)
    print(f"Model loaded: {'✓' if model is not None else '✗'}")
    print(f"Scaler loaded: {'✓' if processor.scaler is not None else '✗'}")
    print("\nSupported genres:", ", ".join(GENRES))
    print("\nStarting server on http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, port=5000)