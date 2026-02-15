import librosa
import numpy as np


def saveAudioToMelSpectogram(audio_path,out_path):
    y, sr = librosa.load(
        audio_path,
        sr=22050)  # Force consistent sample rate

    # min_length = 4096  # Match n_fft
    # if len(y) < min_length:
    #     y = np.pad(
    #         y, (0,
    #             min_length - len(
    #                 y)),
    #         mode='constant')
    #
    # # Adaptive n_fft for short clips
    # n_fft = min(
    #     4096,
    #     len(y))
    # hop_length = n_fft // 32  # Maintain proportional hop
    #
    # mel_spec = librosa.feature.melspectrogram(
    #     y=y,
    #     sr=22050,
    #     n_fft=n_fft,
    #     hop_length=hop_length,
    #     n_mels=256,
    #     fmin=0,
    #     fmax=11025
    # )
    mel_spec = librosa.feature.melspectrogram(
        y=y,

        sr=22050,
        n_fft=2048,
        hop_length=512,
        n_mels=224,
        fmin=20,
        fmax=11025
        # Nyquist frequency for 22050Hz
    )

    mel_spec_db = librosa.power_to_db(
        mel_spec,
        ref=np.max)
    return mel_spec_db