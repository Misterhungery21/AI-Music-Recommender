import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from model import get_embedding


# Load database
embeddings = np.load("embeddings.npy")
song_paths = np.load("song_paths.npy")


# New song to search
query_song = "songs/Sicko_Mode.mp3"


# Create embedding for new song
query_embedding = get_embedding(query_song)


# Compare with every song
similarities = cosine_similarity(
    [query_embedding],
    embeddings
)[0]


# Get top 5 matches
top_indices = similarities.argsort()[-5:][::-1]


print("\nRecommended songs:")
print("------------------")

for index in top_indices:
    print(
        song_paths[index],
        "Similarity:",
        round(similarities[index], 3)
    )