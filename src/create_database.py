import os
import numpy as np
from model import get_embedding


# ----------------------------
# Path to FMA dataset
# ----------------------------

DATASET_PATH = "fma_small"


# ----------------------------
# Create database
# ----------------------------

embeddings = []
song_paths = []

count = 0
skipped = 0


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

            if count % 100 == 0:
                print(f"Processed {count} songs...")

            # Save checkpoint every 500 songs
            if count % 500 == 0:

                np.save(
                    "embeddings.npy",
                    np.array(embeddings)
                )

                np.save(
                    "song_paths.npy",
                    np.array(song_paths)
                )

                print(f"Checkpoint saved ({count} songs)")


        except Exception as e:

            skipped += 1

            print(f"\nSkipped: {path}")
            print(e)


# ----------------------------
# Final save
# ----------------------------

embeddings = np.array(embeddings)
song_paths = np.array(song_paths)


np.save(
    "embeddings.npy",
    embeddings
)

np.save(
    "song_paths.npy",
    song_paths
)


print("\n==============================")
print("Database creation complete!")
print("==============================")

print(f"Songs processed: {len(song_paths)}")
print(f"Songs skipped: {skipped}")
print(f"Embedding shape: {embeddings.shape}")