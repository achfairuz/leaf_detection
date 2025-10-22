import cv2
import numpy as np
import os
import datetime

# Kelas penyakit daun
CLASS_NAMES = ["powdery_mildew", "downy_mildew", "virus_gemini"]

def detect_and_save(model, frame):
    # Preprocess gambar (resize ke input model)
    img = cv2.resize(frame, (224, 224))   # sesuaikan dengan input model kamu
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Prediksi kelas
    pred = model.predict(img)
    class_id = np.argmax(pred)
    class_name = CLASS_NAMES[class_id]
    confidence = pred[0][class_id]

    # Simpan snapshot ke folder dataset
    if confidence > 0.7:  # ambang kepercayaan
        save_dir = os.path.join("dataset", class_name)
        os.makedirs(save_dir, exist_ok=True)

        filename = f"{class_name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S%f')}.jpg"
        filepath = os.path.join(save_dir, filename)

        cv2.imwrite(filepath, frame)
        print(f"Snapshot saved: {filepath}")

    return class_name, confidence
