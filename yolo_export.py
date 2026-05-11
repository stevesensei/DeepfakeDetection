from ultralytics import YOLO

# Load a model
model = YOLO('./misc/yolov8n-face.pt')

# Export the model to ONNX format
model.export(format='onnx')