import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np

def saveAudioToSpectogram(audio_path, out_path):
    y, sr = librosa.load(audio_path, sr=None)  # sr=None preserves original sample rate

    # Compute STFT
    n_fft = 2048       # FFT window size
    hop_length = 512   # Hop (step) size between frames
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length, window='hann')

    # Convert to decibels for visualization
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    # np.save(out_path, S_db)

    # Plot the STFT spectrogram
    # plt.figure(figsize=(10, 6))
    # librosa.display.specshow(S_db, sr=sr, hop_length=hop_length,
    #                          x_axis='time', y_axis='log', cmap='magma')
    # plt.colorbar(format="%+2.0f dB")
    # plt.title("STFT Spectrogram")
    # plt.xlabel("Time (s)")
    # plt.ylabel("Frequency (Hz)")
    # plt.tight_layout()
    # plt.show()
    return S_db


# print(saveAudioToSpectogram("Datasets/MIVIA_ROAD_DB1/audio/A/v2/00001_1.wav"))
