import cv2
import torch
from ultralytics import YOLO
from collections import deque

# Pilih device GPU jika tersedia
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Menggunakan device: {device}")

# Load YOLO model
model = YOLO('model/yolo11x.pt')
model.to(device)

# Buka video
cap = cv2.VideoCapture('sample_video/maling.mp4')

frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

# Buffer stabilisasi (10 frame)
status_buffer = deque(maxlen=10)
count_buffer = deque(maxlen=10)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Deteksi dengan tracking agar stabil (kelas person: 0)
    results = model.track(frame, classes=[0], verbose=False, device=device, persist=True)
    annotated_frame = frame.copy()

    people_count = 0

    # Proses hasil deteksi
    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        people_count = len(boxes)
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # Masukkan ke buffer
    count_buffer.append(people_count)
    status_buffer.append(people_count > 0)

    # Stabilisasi deteksi
    stable_status = sum(status_buffer) >= len(status_buffer) // 2
    stable_count = round(sum(count_buffer) / len(count_buffer))

    # Teks status
    if stable_status:
        status_text = "Deteksi orang: ADA"
        status_color = (0, 0, 255)  # Merah
    else:
        status_text = "Deteksi orang: TIDAK ADA"
        status_color = (0, 255, 0)  # Hijau
        stable_count = 0  # Jika tidak ada orang, anggap 0

    count_text = f"Jumlah orang: {stable_count}"

    # Gambar teks ke frame
    cv2.putText(annotated_frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
    cv2.putText(annotated_frame, count_text, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)

    # Tampilkan frame
    cv2.imshow("Deteksi Orang Stabil + Jumlah", annotated_frame)
    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
