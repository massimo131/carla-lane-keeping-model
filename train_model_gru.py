import os
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Input, Conv2D, Flatten, Dense, GRU, TimeDistributed, Lambda
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Sequence

# CONFIG
IMG_DIR = 'images'
LABELS_FILE = 'sequences_balanced_9.csv'
IMG_WIDTH, IMG_HEIGHT = 200, 66
SEQUENCE_LENGTH = 9
BATCH_SIZE = 32
EPOCHS = 10

# Load prebuilt sequences
print("Loading sequences from CSV...")
df = pd.read_csv(LABELS_FILE)
all_data = df.values.tolist()

# Train/Val Split
sequences = [(row[:-1], row[-1]) for row in all_data] 
train_seqs, val_seqs = train_test_split(sequences, test_size=0.2, shuffle=True)

# Sequence Generator
class GRUDataGenerator(Sequence):
    def __init__(self, sequences, batch_size):
        self.sequences = sequences
        self.batch_size = batch_size

    def __len__(self):
        return int(np.ceil(len(self.sequences) / self.batch_size))

    def __getitem__(self, idx):
        batch = self.sequences[idx * self.batch_size: (idx + 1) * self.batch_size]
        X, y = [], []
        for frame_list, target in batch:
            frames = []
            for fname in frame_list:
                path = os.path.join(IMG_DIR, fname)
                img = Image.open(path).resize((IMG_WIDTH, IMG_HEIGHT))
                img = np.array(img).astype(np.float32) / 255.0
                frames.append(img)
            X.append(frames)
            y.append(target)
        return np.array(X), np.array(y)

# Model
def build_gru_model():
    inp = Input(shape=(SEQUENCE_LENGTH, IMG_HEIGHT, IMG_WIDTH, 3))
    def cnn_block():
        model = Sequential([
            Lambda(lambda x: x, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
            Conv2D(24, (5, 5), strides=(2, 2), activation='relu'),
            Conv2D(36, (5, 5), strides=(2, 2), activation='relu'),
            Conv2D(48, (5, 5), strides=(2, 2), activation='relu'),
            Conv2D(64, (3, 3), activation='relu'),
            Conv2D(64, (3, 3), activation='relu'),
            Flatten()
        ])
        return model

    cnn = cnn_block()
    encoded = TimeDistributed(cnn)(inp)
    gru_out = GRU(128, return_sequences=False)(encoded)
    x = Dense(64, activation='relu')(gru_out)
    x = Dense(32, activation='relu')(x)
    out = Dense(1)(x)

    return Model(inputs=inp, outputs=out)

# Train
print("Building and training the model")
model = build_gru_model()
model.summary()
model.compile(optimizer=Adam(1e-4), loss='mse')

train_gen = GRUDataGenerator(train_seqs, BATCH_SIZE)
val_gen = GRUDataGenerator(val_seqs, BATCH_SIZE)

history = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)

# Save
model.save('lane_model_gru_seq9_csv.h5')
print("Model saved as lane_model_gru_seq9_csv.h5")

# Plot loss
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('GRU Model Loss (9-frame sequence)')
plt.xlabel('Epoch')
plt.ylabel('MSE')
plt.legend()
plt.grid()
plt.savefig('gru_training_loss_seq9_csv.png')
plt.show()