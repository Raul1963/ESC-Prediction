from Backend.Services.PredictionService import \
    PredictionService
from flask import Blueprint, request, jsonify

prediction_bp = Blueprint('prediction_bp', __name__)

class PredictionController:
    def __init__(self):
        self.predictionService = PredictionService()

    @prediction_bp.route('', methods=['POST'])
    def predict(self):
        data = request.files['sound_file']
        return jsonify(self.predictionService.predict(data)), 200