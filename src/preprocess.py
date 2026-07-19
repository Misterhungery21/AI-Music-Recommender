import librosa

# Song ID
audio_path = "songs/Sicko_Mode.mp3"

# Load audio
audio, sample_rate = librosa.load(audio_path, sr=None)

print("Audio loaded successfully!")
print("Sample rate:", sample_rate)
print("Number of samples:", len(audio))
print("Duration:", len(audio) / sample_rate, "seconds")

