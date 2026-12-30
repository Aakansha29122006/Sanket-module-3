import argparse, os
from ultralytics import YOLO
from common import ROOT
p = argparse.ArgumentParser()
p.add_argument("--weights", default="yolov8s-seg.pt")
p.add_argument("--epochs", type=int, default=50)
p.add_argument("--imgsz", type=int, default=512)
p.add_argument("--batch", type=int, default=16)
a = p.parse_args()
data = os.path.join(ROOT, "train", "yolo_ds", "road.yaml")
model = YOLO(a.weights)
model.train(data=data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, project=os.path.join(ROOT, "train", "runs"), name="yolo", exist_ok=True)
