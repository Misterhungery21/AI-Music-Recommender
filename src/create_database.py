import os
import torch
import librosa
import numpy as np
from transformers import ClapProcessor, ClapModel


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


DATASET_PATH = "fma_small"

embeddings = []
song_paths = []


for root, dirs, files in os.walk(DATASET_PATH):

    for file in files:

        if file.endswith(".mp3"):

            path = os.path.join(root, file)

            print("Processing:", path)

            embedding = get_embedding(path)

            embeddings.append(embedding)
            song_paths.append(path)


# Save results
np.save("embeddings.npy", np.array(embeddings))
np.save("song_paths.npy", np.array(song_paths))


print("Finished!")
print("Songs processed:", len(song_paths))