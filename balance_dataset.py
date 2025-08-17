import pandas as pd
import re

# Load and sort full dataset by numeric index in filename
df = pd.read_csv("labels.csv")

# Extract numeric frame index
def extract_index(filename):
    match = re.search(r'\d+', filename)
    return int(match.group()) if match else -1

df['frame_index'] = df['filename'].apply(extract_index)
df = df.sort_values(by='frame_index').reset_index(drop=True)

# Slide a 9-frame window to create valid sequences
SEQUENCE_LENGTH = 9
sequences = []

for i in range(len(df) - SEQUENCE_LENGTH):
    seq = df.iloc[i:i + SEQUENCE_LENGTH]
    indices = seq['frame_index'].tolist()

    # Check that frames are consecutive (difference = 1 between each)
    if all(indices[j] + 1 == indices[j+1] for j in range(SEQUENCE_LENGTH - 1)):
        filenames = seq['filename'].tolist()
        label = seq.iloc[-1]['steering']  # Use last frame's steering
        sequences.append((filenames, label))

# Classify based on final steering
left_seqs = [s for s in sequences if s[1] < -0.15]
right_seqs = [s for s in sequences if s[1] > 0.15]
straight_seqs = [s for s in sequences if -0.15 <= s[1] <= 0.15]

# Balance based on smallest category
min_class_count = min(len(left_seqs), len(right_seqs), len(straight_seqs))
balanced = (
    left_seqs[:min_class_count] +
    right_seqs[:min_class_count] +
    straight_seqs[:min_class_count]
)

# Shuffle and prepare output
import random
random.shuffle(balanced)

# Flatten to rows of frame_1, frame_2, ..., frame_9, label
balanced_rows = [seq[0] + [seq[1]] for seq in balanced]
columns = [f'frame_{i+1}' for i in range(SEQUENCE_LENGTH)] + ['steering']

# Save to CSV
balanced_seq_df = pd.DataFrame(balanced_rows, columns=columns)
balanced_seq_df.to_csv("/mnt/data/sequences_balanced_9.csv", index=False)

# Summary
{
    "Total valid sequences found": len(sequences),
    "Balanced sequences per class": min_class_count,
    "Final total sequences": len(balanced)
}