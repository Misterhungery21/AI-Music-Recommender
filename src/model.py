import torch
import librosa
from transformers import ClapProcessor, ClapModel

MODEL_NAME = "laion/clap-htsat-fused"

print("Loading CLAP model...")

processor = ClapProcessor.from_pretrained(MODEL_NAME)
model = ClapModel.from_pretrained(MODEL_NAME)

print("CLAP loaded!")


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

    embedding = output.pooler_output.squeeze()

    return embedding.numpy()