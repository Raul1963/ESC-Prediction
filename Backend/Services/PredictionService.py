import joblib
import keras
from keras.src.utils import \
    load_img

from saveAudioToMelSpectogram import saveAudioToMelSpectogram
from saveMelSpectogram import \
    save_mel_image


class PredictionService:
    SPECTROGRAM_SHAPE = (224, 224)
    def __init__(self):
        self.feature_extractor = keras.models.load("../ML_Models/feature_extractor.keras")
        self.classifier = joblib.load("../ML_Models/svm_classifier.joblib")


    def predict(self, input_data):
        # Preprocess the input data as needed
        processed_data = self.preprocess(input_data)

        # Make a prediction using the model
        features = self.feature_extractor.predict(processed_data)
        prediction = self.classifier.predict(features)

        # Postprocess the prediction if necessary
        result = self.postprocess(prediction)

        return result

    def preprocess(self, input_data):
        # Implement any necessary preprocessing steps here
        mel_spec_db = saveAudioToMelSpectogram(input_data, f"{input_data}.png")
        save_mel_image(mel_spec_db, f"{input_data}.png")
        return load_img(f"../Data/DetectedAudioImages/{input_data}.png", target_size=self.SPECTROGRAM_SHAPE)

    def postprocess(self, prediction):
        # Implement any necessary postprocessing steps here
        return prediction