import cv2
import numpy as np
import os

# ================================
# Paths
# ================================
video_path = 'bag.mp4'
frames_folder = 'frames'
canny_folder = 'edges_canny'
harris_folder = 'edges_harris'
laplacian_folder = 'edges_laplacian'

output_video_canny = 'canny_output.mp4'
output_video_harris = 'harris_output.mp4'
output_video_laplacian = 'laplacian_output.mp4'

# Create folders if not exist
os.makedirs(frames_folder, exist_ok=True)
os.makedirs(canny_folder, exist_ok=True)
os.makedirs(harris_folder, exist_ok=True)
os.makedirs(laplacian_folder, exist_ok=True)

# ================================
# Open video
# ================================
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise Exception("❌ Could not open video file")

# Get video info for output
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define codecs and video writers
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
canny_writer = cv2.VideoWriter(output_video_canny, fourcc, fps, (width, height), False)      # grayscale
harris_writer = cv2.VideoWriter(output_video_harris, fourcc, fps, (width, height))           # color
laplacian_writer = cv2.VideoWriter(output_video_laplacian, fourcc, fps, (width, height), False)  # grayscale

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # -------------------------
    # 1️⃣ Add Gaussian noise
    # -------------------------
    noise = np.random.normal(0, 15, frame.shape).astype(np.int16)
    noisy_frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    #noisy_frame = frame  # Comment this line to see the effect of noise
    # -------------------------
    # 2️⃣ Convert to grayscale
    # -------------------------
    gray = cv2.cvtColor(noisy_frame, cv2.COLOR_BGR2GRAY)

    # -------------------------
    # 3️⃣ Canny edge detection
    # -------------------------
    canny_edges = cv2.Canny(gray, 100, 200)

    # -------------------------
    # 4️⃣ Harris corner detection
    # -------------------------
    gray_float = np.float32(gray)
    harris_dst = cv2.cornerHarris(gray_float, blockSize=2, ksize=3, k=0.04)
    harris_dst = cv2.dilate(harris_dst, None)

    harris_result = noisy_frame.copy()
    harris_result[harris_dst > 0.01 * harris_dst.max()] = [0, 0, 255]

    # -------------------------
    # 5️⃣ Laplacian (Second Derivative) Edge Detection
    # -------------------------
    # Grayscale + Blur
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3,3), 0)

    # Laplacian
    laplacian = cv2.Laplacian(blurred, cv2.CV_64F)
    laplacian = np.uint8(np.absolute(laplacian))

    # Optional: enhance contrast
    laplacian = cv2.convertScaleAbs(laplacian, alpha=1.5)

    # Optional: Threshold
    _, laplacian_edges = cv2.threshold(laplacian, 30, 255, cv2.THRESH_BINARY)

    cv2.imshow('Laplacian Edges', laplacian_edges)
                    # convert back to uint8

    # -------------------------
    # 6️⃣ Show live output (resized)
    # -------------------------
    display_h = height // 4
    display_w = width // 4

    resized_original = cv2.resize(noisy_frame, (display_w, display_h))
    resized_canny = cv2.resize(canny_edges, (display_w, display_h))
    resized_harris = cv2.resize(harris_result, (display_w, display_h))
    resized_laplacian = cv2.resize(laplacian, (display_w, display_h))

    cv2.imshow('Original + Noise', resized_original)
    cv2.imshow('Canny Edges', resized_canny)
    cv2.imshow('Harris Corners', resized_harris)
    cv2.imshow('Laplacian Edges', resized_laplacian)

    # Press 'q' to stop early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    # -------------------------
    # 7️⃣ Save outputs
    # -------------------------
    cv2.imwrite(f'{frames_folder}/frame_{frame_count:04d}.png', gray)
    cv2.imwrite(f'{canny_folder}/canny_{frame_count:04d}.png', canny_edges)
    cv2.imwrite(f'{harris_folder}/harris_{frame_count:04d}.png', harris_result)
    cv2.imwrite(f'{laplacian_folder}/laplacian_{frame_count:04d}.png', laplacian)

    canny_writer.write(canny_edges)
    harris_writer.write(harris_result)
    laplacian_writer.write(laplacian)

    frame_count += 1

cap.release()
canny_writer.release()
harris_writer.release()
laplacian_writer.release()
cv2.destroyAllWindows()

print(f"✅ Done! Processed {frame_count} frames")
print(f"🎥 Saved Canny video as: {output_video_canny}")
print(f"🎥 Saved Harris video as: {output_video_harris}")
print(f"🎥 Saved Laplacian video as: {output_video_laplacian}")
