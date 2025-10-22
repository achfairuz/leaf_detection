import cv2
import tkinter as tk
from PIL import Image, ImageTk
from .model_loader import load_model
from .detection_service import detect_and_save

class CameraGUI:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)

        # Load model
        self.model = load_model()

        # Buka kamera
        self.cap = cv2.VideoCapture(0)

        # Label untuk video
        self.canvas = tk.Label(window)
        self.canvas.pack()

        # Label untuk prediksi
        self.label_text = tk.StringVar()
        self.label_text.set("Deteksi: -")
        self.label = tk.Label(window, textvariable=self.label_text, font=("Arial", 14), fg="green")
        self.label.pack()

        # Tombol keluar
        self.btn_quit = tk.Button(window, text="Keluar", width=20, command=self.quit)
        self.btn_quit.pack(anchor=tk.CENTER, expand=True)

        # Update frame
        self.update_frame()
        self.window.mainloop()

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            # Prediksi penyakit
            class_name, confidence = detect_and_save(self.model, frame)

            # Tampilkan hasil prediksi di label
            self.label_text.set(f"Deteksi: {class_name} ({confidence:.2f})")

            # Convert frame ke format Tkinter
            cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(cv2image)
            imgtk = ImageTk.PhotoImage(image=img)

            self.canvas.imgtk = imgtk
            self.canvas.configure(image=imgtk)

        # Update tiap 30ms
        self.window.after(30, self.update_frame)

    def quit(self):
        self.cap.release()
        self.window.destroy()

def start_gui_camera():
    CameraGUI(tk.Tk(), "Leaf Disease Detection - GUI")
