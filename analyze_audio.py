
import numpy as np
import matplotlib.pyplot as plt
from scipy.io.wavfile import read

import glob

files = glob.glob("recordings/*.wav")

if not files:
    print("No WAV files found!")
    exit()

filename = files[-1]

print("Analyzing:", filename)

rate, audio = read(filename)
audio = audio.astype(np.float64)

print("\n--- AUDIO INFORMATION ---")
print("Sample rate:", rate)
print("Duration:", len(audio) / rate)
print("Minimum:", np.min(audio))
print("Maximum:", np.max(audio))
print("RMS:", np.sqrt(np.mean(audio ** 2)))

print("\n--- 0.5 SECOND SEGMENTS ---")

for i in range(4):
    segment = audio[int(i*0.5*rate):int((i+1)*0.5*rate)]

    rms = np.sqrt(np.mean(segment**2))
    peak = np.max(np.abs(segment))

    print(f"{i*0.5:.1f}-{(i+1)*0.5:.1f}s: RMS={rms:.1f}, Peak={peak:.1f}")

plt.figure(figsize=(12,4))
plt.plot(np.arange(len(audio))/rate, audio)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Recorded audio")
plt.grid()
plt.show()


# Normalize audio for easier listening
normalized = audio / (np.max(np.abs(audio)) + 1e-9)

from scipy.io.wavfile import write

write(
    "recordings/normalized.wav",
    rate,
    (normalized * 30000).astype(np.int16)
)

print("Normalized audio saved!")