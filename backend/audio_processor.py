import librosa
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle
import os

class AudioProcessor:
    def __init__(self, sr=22050, n_mfcc=13, n_fft=2048, hop_length=512):
        """
        Initialize audio processor
        sr: sampling rate
        n_mfcc: number of MFCC coefficients
        n_fft: FFT window size
        hop_length: number of samples between successive frames
        """
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.scaler = None
        
    def extract_features(self, audio_path):
        """Extract comprehensive audio features"""
        try:
            # Load audio file (first 30 seconds)
            y, sr = librosa.load(audio_path, sr=self.sr, duration=30)
            
            features_list = []
            
            # 1. MFCC features (most important)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
            features_list.extend(np.mean(mfcc, axis=1))  # 13 features
            features_list.extend(np.std(mfcc, axis=1))   # 13 features
            
            # 2. Chroma features
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            features_list.append(np.mean(chroma))
            features_list.append(np.std(chroma))
            
            # 3. Spectral Centroid
            spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
            features_list.append(np.mean(spec_cent))
            features_list.append(np.std(spec_cent))
            
            # 4. Spectral Rolloff
            spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            features_list.append(np.mean(spec_rolloff))
            features_list.append(np.std(spec_rolloff))
            
            # 5. Zero Crossing Rate
            zcr = librosa.feature.zero_crossing_rate(y)
            features_list.append(np.mean(zcr))
            features_list.append(np.std(zcr))
            
            # 6. Tempo
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            features_list.append(np.mean(tempo))
            
            # 7. Spectral Bandwidth
            spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
            features_list.append(np.mean(spec_bw))
            features_list.append(np.std(spec_bw))
            
            # Convert to numpy array
            feature_vector = np.array(features_list)
            
            return feature_vector
            
        except Exception as e:
            raise Exception(f"Error extracting features: {str(e)}")
    
    def scale_features(self, features):
        """Scale features using fitted scaler"""
        if self.scaler is None:
            raise Exception("Scaler not fitted. Please fit scaler first or load it.")
        return self.scaler.transform(features.reshape(1, -1))
    
    def fit_scaler(self, features_array):
        """Fit feature scaler on training data"""
        self.scaler = StandardScaler()
        self.scaler.fit(features_array)
    
    def save_scaler(self, path):
        """Save scaler to file"""
        if self.scaler is not None:
            with open(path, 'wb') as f:
                pickle.dump(self.scaler, f)
            print(f"✓ Scaler saved to {path}")
    
    def load_scaler(self, path):
        """Load scaler from file"""
        if os.path.exists(path):
            with open(path, 'rb') as f:
                self.scaler = pickle.load(f)
            print(f"✓ Scaler loaded from {path}")
        else:
            print(f"⚠ Scaler file not found at {path}")