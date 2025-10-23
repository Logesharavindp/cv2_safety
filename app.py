import cv2
from ultralytics import YOLO

# === Configuration ===
video_path = "Safety_Full_Hat_and_Vest.avi"   
output_path = "output.mp4"                             
model_name = "ppe.pt"                                   
confidence_threshold = 0.98                             

# === Load the YOLO model ===
model = YOLO(model_name)

# === Define colors for each class (except Person) ===
colors = {
    "Hardhat": (0, 255, 0),         # Green
    "Safety Vest": (255, 255, 0),   # Cyan
    "Mask": (255, 0, 0),            # Blue
    "Gloves": (255, 0, 255),        # Magenta
}

# === Initialize Video Capture ===
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

# === Get video details ===
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# === Initialize video writer ===
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

# === Process video frames ===
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO inference on the frame
    results = model(frame, verbose=False)

    # Draw bounding boxes
    for r in results:
        boxes = r.boxes
        for box in boxes:
            conf = float(box.conf[0])
            if conf < confidence_threshold:
                continue

            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            # Skip "Person" detections
            if label.lower() == "person":
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Pick color for this class
            color = colors.get(label, (255, 255, 255))  # Default white if not found

            # Draw thinner rectangle and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)  # thinner box
            cv2.putText(
                frame,
                f"{label}",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.2,     # slightly smaller font
                color,
                1        # thinner text
            )

    # Write frame to output
    out.write(frame)

# === Cleanup ===
cap.release()
out.release()
cv2.destroyAllWindows()

print(f" Object detection complete. Output saved to {output_path}")