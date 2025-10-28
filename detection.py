import cv2
import torch

# load yolov5 model (replace 'yolov5s.pt' with your custom .pt model)
model = torch.hub.load('ultralytics/yolov5', 'custom', path=r'C:\\Users\\larry\\Desktop\\CameraFeedProject\\CatDetectionModel\\CatDetectionOpenCVScript\\best.pt')

# open the camera or video file
cap = cv2.VideoCapture(0)  # Use 0 for the default camera, or provide a video file path

# set desired resolution (optional)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# check the actual resolution
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Camera resolution: {frame_width} x {frame_height}")

# process video frame by frame
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # convert BGR cv2 to rgb (yolov5 expects rgb)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # detect
    results = model(rgb_frame)

    # get detection results
    detections = results.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2, conf, class]
    
    # draw bounding boxes and labels
    for det in detections:
        x1, y1, x2, y2, conf, cls = det
        label = f"{model.names[int(cls)]} {conf:.2f}"  # Class name and confidence
        
        # Draw rectangle and label on the frame
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

   
    cv2.imshow("YOLOv5 Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()