import numpy as np
from app.config.config import Config
from .preprocessing import Preprocessor


class Predictor:
    
    def __init__(self, model, frame):
        self.model = model
        self.frame = frame
    
    def predict(self):
        processed = Preprocessor.preprocess_image(frame=self.frame)
        prediction = self.model.predict(processed, verbose=0)
        idx = np.argmax(prediction)
        label = Config.CLASS_NAMES[idx]
        confidence = prediction[0][idx] * 100
        return label, confidence
        