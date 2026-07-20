import numpy as np
from model import get_embedding


# Load existing database
embeddings = np.load("embeddings.npy")
song_paths = np.load("song_paths.npy")


# New song you want to add
new_song_path = "songs/XO.mp3"


# Create embedding using CLAP
new_embedding = get_embedding(new_song_path)


# Add embedding to database
embeddings = np.vstack([
    embeddings,
    new_embedding
])


# Add song path
song_paths = np.append(
    song_paths,
    new_song_path
)


# Save updated database
np.save("embeddings.npy", embeddings)
np.save("song_paths.npy", song_paths)


print("Song added successfully!")
print("New database size:", embeddings.shape)