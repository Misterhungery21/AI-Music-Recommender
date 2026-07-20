import os
import numpy as np
import librosa
import torch
from transformers import ClapProcessor, ClapModel

# ----------------------------
# Load CLAP model
# ----------------------------

MODEL_NAME = "laion/clap-htsat-fused"

print("Loading CLAP model...")

processor = ClapProcessor.from_pretrained(MODEL_NAME)
model = ClapModel.from_pretrained(MODEL_NAME)

print("CLAP loaded!\n")

# ----------------------------
# Path to your FMA dataset
# ----------------------------

DATASET_PATH = "fma_small"

# ----------------------------
# Function to generate an embedding
# ----------------------------

def get_embedding(audio_path):

    # Load audio at 48kHz (required by CLAP)
    audio, sample_rate = librosa.load(
        audio_path,
        sr=48000,
        mono=True
    )

    # Prepare audio for CLAP
    inputs = processor(
        audio=audio,
        sampling_rate=sample_rate,
        return_tensors="pt"
    )

    # Generate embedding
    with torch.no_grad():
        output = model.get_audio_features(**inputs)

    # Extract embedding vector
    embedding = output.pooler_output.squeeze()

    # Convert PyTorch tensor → NumPy array
    return embedding.numpy()

# ----------------------------
# Create database
# ----------------------------

embeddings = []
song_paths = []

count = 0

for root, dirs, files in os.walk(DATASET_PATH):

    for file in files:

        if not file.endswith(".mp3"):
            continue

        path = os.path.join(root, file)

        try:

            embedding = get_embedding(path)

            embeddings.append(embedding)
            song_paths.append(path)

            count += 1

            # Progress update every 100 songs
            if count % 100 == 0:
                print(f"Processed {count} songs...")

            # Save every 500 songs as a checkpoint
            if count % 500 == 0:

                np.save("embeddings.npy", np.array(embeddings))
                np.save("song_paths.npy", np.array(song_paths))

                print(f"Checkpoint saved ({count} songs).")

        except Exception as e:

            print(f"Skipped {path}")
            print(e)

# ----------------------------
# Final save
# ----------------------------

embeddings = np.array(embeddings)

np.save("embeddings.npy", embeddings)
np.save("song_paths.npy", np.array(song_paths))

print("\n==============================")
print("Database creation complete!")
print("==============================")
print(f"Songs processed: {len(song_paths)}")
print(f"Embedding shape: {embeddings.shape}")