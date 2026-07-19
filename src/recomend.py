import torch
import librosa
import numpy as np
from transformers import ClapProcessor, ClapModel
from sklearn.metrics.pairwise import cosine_similarity


MODEL_NAME = "laion/clap-htsat-fused"


# Load CLAP
processor = ClapProcessor.from_pretrained(MODEL_NAME)
model = ClapModel.from_pretrained(MODEL_NAME)


def get_embedding(audio_path):

    audio, sample_rate = librosa.load(
        audio_path,
        sr=48000,
        mono=True
    )

    inputs = processor(
        audio=audio,
        sampling_rate=sample_rate,
        return_tensors="pt"
    )

    with torch.no_grad():
        output = model.get_audio_features(**inputs)

    embedding = output.pooler_output

    return embedding.squeeze().numpy()



# Load database
database_embeddings = np.load("embeddings.npy")
song_paths = np.load("song_paths.npy")


# New song
new_song = "songs/your_song.mp3"

new_embedding = get_embedding(new_song)


# Compare
similarities = cosine_similarity(
    [new_embedding],
    database_embeddings
)[0]


# Get top 5 matches
top_indices = similarities.argsort()[-5:][::-1]


print("\nRecommended songs:")

for index in top_indices:
    print(
        song_paths[index],
        "Similarity:",
        similarities[index]
    )