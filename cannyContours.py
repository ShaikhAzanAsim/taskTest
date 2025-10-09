import cv2
import numpy as np
import os

# ============================
# Paths
# ============================
video_path = 'bag.mp4'
output_video_path = 'CannyContours.mp4'

# ============================
# Open video
# ============================
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise Exception("❌ Could not open video file")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# ============================
# Video Writer (Output)
# ============================
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

# ============================
# Processing Loop
# ============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 1️⃣ Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 2️⃣ Canny Edge Detection
    edges = cv2.Canny(gray, 100, 200)

    # 3️⃣ Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 4️⃣ Draw bounding boxes on a copy of the original frame
    result_frame = frame.copy()
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 5000:  # filter small noise contours
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(result_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # 5️⃣ Show live output resized (1/4 size)
    display_w = width // 4
    display_h = height // 4
    resized_display = cv2.resize(result_frame, (display_w, display_h))
    cv2.imshow('Canny + Contours Detection', resized_display)

    # 6️⃣ Save processed frame to output video
    out_writer.write(result_frame)

    # Press 'q' to quit early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ============================
# Cleanup
# ============================
cap.release()
out_writer.release()
cv2.destroyAllWindows()

print(f"✅ Done! Output video saved as: {output_video_path}")
