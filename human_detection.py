import cv2
from ultralytics import YOLO

# Load YOLOv5n
model = YOLO('model/yolov5lu.pt')

# Buka video CCTV
cap = cv2.VideoCapture('sample_video/cctv_komplek_2.mp4')

#from webcam
# cap = cv2.VideoCapture(0)

# Ukuran frame
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Deteksi objek (khusus class 'person' = 0)
    results = model(frame, classes=[0], verbose=False, device='cuda')
    annotated_frame = frame.copy()

    person_detected = False

    # Loop hasil deteksi
    if results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()

        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            person_detected = True

    # Tampilkan status deteksi
    if person_detected:
        status_text = "Deteksi orang: ADA"
        color = (0, 0, 255)  # Merah
    else:
        status_text = "Deteksi orang: TIDAK ADA"
        color = (0, 255, 0)  # Hijau

    cv2.putText(annotated_frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # Tampilkan hasil
    cv2.imshow("Deteksi Orang", annotated_frame)
    if cv2.waitKey(1) == 27:  # ESC
        break
    

cap.release()
cv2.destroyAllWindows()
