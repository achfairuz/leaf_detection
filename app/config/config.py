import os
from dotenv import load_dotenv

load_dotenv()  

class Config:
    MODEL_PATH = "../models/melon_model.h5"
    IMG_SIZE = 600
    CLASS_NAMES = ["Sehat", "Powdery Mildew", "Downy Mildew", "Bacterial Spot"]