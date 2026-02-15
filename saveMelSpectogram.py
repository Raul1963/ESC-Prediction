import matplotlib.pyplot as plt
import librosa.display

def save_mel_image(mel_spec_db, out_path, sr=22050):
    plt.figure(figsize=(2.56, 2.56), dpi=100)
    librosa.display.specshow(
        mel_spec_db,
        sr=sr,
        x_axis='time',
        y_axis='mel',
        cmap='magma'
    )
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight', pad_inches=0)
    plt.close()