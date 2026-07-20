import torch
import librosa
from transformers import ClapProcessor, ClapModel

MODEL_NAME = "laion/clap-htsat-fused"

print("Loading CLAP model...")

processor = ClapProcessor.from_pretrained(MODEL_NAME)
model = ClapModel.from_pretrained(MODEL_NAME)

model.eval()

print("CLAP loaded!")


def get_embedding(audio_path):

    # Load audio at CLAP's expected sample rate
    audio, sample_rate = librosa.load(
        audio_path,
        sr=48000,
        mono=True
    )

    # Convert audio into CLAP input format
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

    # Normalize for cosine similarity
    embedding = torch.nn.functional.normalize(
        embedding,
        dim=0
    )

    return embedding.cpu().numpy()