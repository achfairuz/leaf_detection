import cv2


def draw_label(frame, text, position=(30, 30)):
    cv2.putText(frame,text, position, cv2.FONT_HERSHEY_SIMPLEX,1.2, (0, 255, 0), 3)
    return frame