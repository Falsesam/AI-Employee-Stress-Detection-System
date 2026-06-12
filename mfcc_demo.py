import os
import librosa
import numpy as np
import matplotlib.pyplot as plt

folder = "dataset"

# 🔥 find ANY wav file inside subfolders
wav_files = []
for root, dirs, files in os.walk(folder):
    for f in files:
        if f.endswith(".wav"):
            wav_files.append(os.path.join(root, f))

if len(wav_files) == 0:
    print("❌ No WAV files found in dataset")
    exit()

path = wav_files[0]
print("Using file:", path)

audio, sr = librosa.load(path)

mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
mfcc_mean = np.mean(mfcc, axis=1)

plt.figure(figsize=(10,5))
plt.bar(range(len(mfcc_mean)), mfcc_mean, color='skyblue')

plt.title("MFCC Feature Representation (Bar Chart)")
plt.xlabel("MFCC Coefficient")
plt.ylabel("Value")

plt.show()