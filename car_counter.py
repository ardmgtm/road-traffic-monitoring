import cv2
import numpy as np
from ultralytics import YOLO

# Gunakan model YOLOv5 kecil
model = YOLO('model/yolov9c.pt')  # ganti jika kamu punya model custom

# Load video CCTV
cap = cv2.VideoCapture('sample_video/traffic.mp4')

# Dimensi frame
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

# Posisi garis batas bawah (dalam 80% tinggi)
line_position = int(frame_height * 0.8)
offset = 6  # toleransi

# Counter kendaraan
counter = {
    "left": 0,
    "right": 0
}

# Riwayat posisi ID
track_history = {}

# Fungsi status kepadatan
def get_density_status(count):
    return "Padat" if count >= 10 else "Lancar"

def get_status_color(status):
    return (0, 0, 255) if status == "Padat" else (0, 255, 0)


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, classes=[2, 3, 5, 7], verbose=False, device='cuda')
    annotated_frame = frame.copy()

    # Deteksi kendaraan saat ini
    left_detected = 0
    right_detected = 0

    if results[0].boxes.id is not None:
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        boxes = results[0].boxes.xyxy.cpu().numpy()

        for id_, box in zip(ids, boxes):
            x1, y1, x2, y2 = map(int, box)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # Kiri atau kanan
            is_left = cx < frame_width // 2
            if is_left:
                left_detected += 1
            else:
                right_detected += 1

            # Simpan posisi sebelumnya
            prev_cy = track_history.get(id_, {}).get("cy")
            track_history[id_] = {"cy": cy, "cx": cx}

            # Periksa apakah melintasi garis
            if prev_cy is not None:
                if (prev_cy < line_position <= cy) or (prev_cy > line_position >= cy):
                    is_left = cx < frame_width // 2

                    if is_left:
                        counter["left"] += 1
                    else:
                        counter["right"] += 1

            # Gambar kotak dan titik
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(annotated_frame, (cx, cy), 4, (0, 0, 255), -1)

    # Garis batas
    cv2.line(annotated_frame, (0, line_position), (frame_width, line_position), (255, 0, 255), 2)

    # Hitung status
    status_left = get_density_status(left_detected)
    status_right = get_density_status(right_detected)

    # Posisi teks
    x_left = 10
    x_right = frame_width - 280

    # Jalur kiri
    cv2.putText(annotated_frame, "Jalur Kiri", (x_left, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    cv2.putText(annotated_frame, f"Terlewati: {counter['left']}", (x_left, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    cv2.putText(annotated_frame, f"Kepadatan: {left_detected}", (x_left, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    cv2.putText(annotated_frame, f"Status: {status_left}", (x_left, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, get_status_color(status_left), 2)

    # Jalur kanan
    cv2.putText(annotated_frame, "Jalur Kanan", (x_right, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    cv2.putText(annotated_frame, f"Terlewati: {counter['right']}", (x_right, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    cv2.putText(annotated_frame, f"Kepadatan: {right_detected}", (x_right, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    cv2.putText(annotated_frame, f"Status: {status_right}", (x_right, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, get_status_color(status_right), 2)

    # Tampilkan frame
    cv2.imshow("Traffic Density Counter", annotated_frame)
    if cv2.waitKey(1) == 27:  # ESC
        break

    print(f"Left: {counter['left']}, Right: {counter['right']}")

cap.release()
cv2.destroyAllWindows()