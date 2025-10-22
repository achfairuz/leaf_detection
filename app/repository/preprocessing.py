import cv2
import numpy as np
from app.config.config import Config

class Preprocessor:
    @staticmethod
    def preprocess_image(frame):
        img = cv2.resize(frame, (Config.IMG_SIZE, Config.IMG_SIZE))
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)  # Add batch dimension
        return img