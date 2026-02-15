import os
import pandas as pd

from saveAudioToMelSpectogram import \
    saveAudioToMelSpectogram

from saveAudioToSpectogram import saveAudioToSpectogram
from SaveSpectogram import save_stft_image
from saveMelSpectogram import \
    save_mel_image


def saveAllSpectograms():
    metadata = pd.read_csv("Datasets/UrbanSoundAndCarCrash/UrbanSound8K.csv")

    for _, row in metadata.iterrows():
        fold = row['fold']
        file_name = row['slice_file_name']
        file_path = f"Datasets/UrbanSoundAndCarCrash/fold{fold}/{file_name}"
        out_dir = f"Datasets/ESC_MelSpectograms/fold{fold}"
        os.makedirs(out_dir,exist_ok=True)
        out_path = os.path.join(out_dir,file_name.replace('.wav','.png'))

        if not os.path.exists(out_path):
            S_db = saveAudioToMelSpectogram(file_path,out_path)
            out_path = out_path.replace('.npy','.png')
            if os.path.exists(out_path):
                break
            save_mel_image(S_db,out_path)
            print(f"Saved: {file_name} → {out_path}")
