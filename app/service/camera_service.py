import cv2
from .model_loader import load_model
from .detection_service import detect_and_save

def start_camera():
    model = load_model()
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Deteksi penyakit
        class_name, confidence = detect_and_save(model, frame)

        # Tampilkan hasil di frame
        label = f"{class_name} ({confidence:.2f})"
        cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("Leaf Disease Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):  # tekan 'q' untuk keluar
            break

    cap.release()
    cv2.destroyAllWindows()
