from flask import Flask

from Backend.Controllers.PredictionController import prediction_bp


def create_app():

    app = Flask(__name__)

    app.register_blueprint(prediction_bp, url_prefix='api/predict')

    return app