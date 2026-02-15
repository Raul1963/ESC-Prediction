import matplotlib.pyplot as plt
import librosa.display

def save_stft_image(S_db, out_path):
    plt.figure(figsize=(2.56, 2.56), dpi=100)  # 256x256 pixels
    librosa.display.specshow(S_db, cmap='magma')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight', pad_inches=0)
    plt.close()