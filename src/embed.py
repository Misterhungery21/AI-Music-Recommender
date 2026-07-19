import torch
import librosa
from transformers import ClapProcessor, ClapModel

MODEL_NAME = "laion/clap-htsat-fused"

# Load CLAP model
processor = ClapProcessor.from_pretrained(MODEL_NAME)
model = ClapModel.from_pretrained(MODEL_NAME)

# Load your song
audio_path = "songs/Sicko_Mode.mp3"  # change this

audio, sample_rate = librosa.load(
    audio_path,
    sr=48000,
    mono=True
)

print("Audio loaded!")
print("Sample rate:", sample_rate)

# Prepare audio for CLAP
inputs = processor(
    audio=audio,
    sampling_rate=sample_rate,
    return_tensors="pt"
)

# Generate embedding
with torch.no_grad():
    output = model.get_audio_features(**inputs)

# Extract embedding
audio_embedding = output.pooler_output

print("Embedding created!")
print("Embedding shape:", audio_embedding.shape)
print(audio_embedding)