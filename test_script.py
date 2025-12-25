from ultralytics import YOLO

# Load your best.pt weights
model = YOLO("best.pt")

results = model.predict(source="sample.jpg", conf=0.25, save=True)
results2 = model.predict(source="sample2.jpg", conf=0.25, save=True)
