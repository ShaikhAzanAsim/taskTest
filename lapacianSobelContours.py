import cv2
import numpy as np

# ============================
# Paths
# ============================
video_path = 'bag.mp4'
output_video_path = 'LaplacianSobelContours.mp4'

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

    # 2️⃣ Apply Sobel filters (X and Y)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)  # horizontal edges
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)  # vertical edges

    # Convert to 8-bit images
    sobelx = cv2.convertScaleAbs(sobelx)
    sobely = cv2.convertScaleAbs(sobely)

    # Combine Sobel X and Y
    sobel_combined = cv2.addWeighted(sobelx, 0.5, sobely, 0.5, 0)

    # 3️⃣ Apply Laplacian
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian = cv2.convertScaleAbs(laplacian)

    # 4️⃣ Threshold Laplacian to get clear edges
    _, laplacian_thresh = cv2.threshold(laplacian, 30, 255, cv2.THRESH_BINARY)

    # 5️⃣ Find contours on Laplacian edges
    contours, _ = cv2.findContours(laplacian_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    result_frame = frame.copy()
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 500:  # filter small edges
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(result_frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

    # 6️⃣ Show live output (resized to 1/4)
    display_w = width // 4
    display_h = height // 4
    display_result = cv2.resize(result_frame, (display_w, display_h))
    cv2.imshow('Laplacian + Sobel + Contours', display_result)

    # Optional: You can also view edge maps live
    # cv2.imshow('Sobel Combined', cv2.resize(sobel_combined, (display_w, display_h)))
    # cv2.imshow('Laplacian Edges', cv2.resize(laplacian_thresh, (display_w, display_h)))

    # 7️⃣ Save processed frame to video
    out_writer.write(result_frame)

    # Press 'q' to exit early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ============================
# Cleanup
# ============================
cap.release()
out_writer.release()
cv2.destroyAllWindows()

print(f"✅ Done! Output video saved as: {output_video_path}")
