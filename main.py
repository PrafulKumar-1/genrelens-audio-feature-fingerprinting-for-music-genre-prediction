import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# Function to extract audio features (simplified)
def extract_features(y, sr):
    # Calculate basic features (replace with more comprehensive feature extraction)
    chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr)
    rmse = librosa.feature.rms(y=y)
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y=y)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20) # Reduced MFCC components for simplicity

    # Aggregate features
    features = {
        'chroma_stft_mean': np.mean(chroma_stft),
        'rmse_mean': np.mean(rmse),
        'spec_cent_mean': np.mean(spec_cent),
        'spec_bw_mean': np.mean(spec_bw),
        'rolloff_mean': np.mean(rolloff),
        'zcr_mean': np.mean(zcr)
    }

    for i in range(mfcc.shape[0]):
        features[f'mfcc{i+1}_mean'] = np.mean(mfcc[i])

    return features

# Generate synthetic audio data and labels
# Replace this with loading your actual audio data
def generate_synthetic_data(num_samples_per_genre=5):
    genres = ['pop', 'rock', 'jazz']
    data = []
    labels = []

    for genre in genres:
        for i in range(num_samples_per_genre):
            # Create dummy audio data (replace with actual audio loading)
            sr = 22050  # Sample rate
            duration = 5  # seconds
            y = np.random.randn(sr * duration)  # Synthetic audio signal

            features = extract_features(y, sr)
            data.append(features)
            labels.append(genre)

    return data, labels

# Create synthetic data
data, labels = generate_synthetic_data()

# Convert data to pandas DataFrame
df = pd.DataFrame(data)
df['label'] = labels

# Prepare data for training
X = df.drop('label', axis=1)
y = df['label']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train a Gaussian Naive Bayes classifier
model = GaussianNB()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

print("Classification Report:")
print(classification_report(y_test, y_pred))