# Training the four road-blockage models (run on a GPU PC)

Folder layout expected (run everything from the `train` folder):
```
rescuenet_road_blockage/
  labels.csv   masks/   images/   (images from build_images.py)
  train/       (these scripts)
```

## 1. Prepare data
1. Unzip masks.zip so that masks/ exists in rescuenet_road_blockage/.
2. From rescuenet_road_blockage/: python build_images.py   (creates images/)

## 2. Install
pip install torch torchvision segmentation-models-pytorch timm ultralytics opencv-python pillow numpy

## 3. Train the three segmentation models
    python train_smp.py --model effnet --epochs 30 --size 256 --batch 16
    python train_smp.py --model ynet   --epochs 30 --size 256 --batch 16
    python train_smp.py --model cnet   --epochs 30 --size 256 --batch 16
Checkpoints go to train/runs/<model>.pt (best validation blocked IoU).

## 4. Train YOLO segmentation
    python prep_yolo.py
    python train_yolo.py --weights yolov8s-seg.pt --epochs 50 --imgsz 512 --batch 16
Weights go to train/runs/yolo/weights/best.pt.

## 5. Compare on the test split
    python evaluate.py
Writes train/runs/comparison.json and prints the best model. Best = lowest blocked-% error on test
(mean absolute difference between predicted and true blocked %). Each row also shows blocked IoU
and how often the model gets "0% vs above 0%" right.

## Model notes
- effnet: U-Net with EfficientNet-B0 encoder (segmentation_models_pytorch).
- ynet: STAND-IN. Implemented as U-Net++ with ResNet34 encoder, because the exact YNet architecture
  was not specified. Replace smp_models.py / train_smp.py build() if you have the real design.
- cnet: STAND-IN. U-Net with ConvNeXt-Tiny encoder (timm), because the exact CNet design was not specified.
- yolo: YOLOv8s-seg, 2 classes (road_clear, road_blocked).

## Percentage rule
blocked % = 100 x blocked pixels / (clear + blocked). If the model predicts no blocked road pixels,
the result is exactly 0%.

## Caveats
- Trained on Hurricane Michael UAV images only; results may not transfer to other scenes.
- The test split here is the mirror's split (305 images), not the paper's official split.

## Road obstruction model (recommended)
Files: prepare_cache.py, road_model.py, train_road.py, predict_road.py. Saved model: runs/road_model.pt.

    python predict_road.py photo.jpg --overlay out
    python predict_road.py ..\images\<id>.png --dataset-image

Output = share of the visible road area that is blocked. road_model.pt is runs/rgb_seed2.pt, chosen on the
validation split from three seeds, their average (select_model.py) and the earlier model (runs/road_seed0.pt).

Test split (305 images), 95% ranges in brackets:
- Mean error 8.0 points [5.4, 10.9]; always answering 0% scores 18.6.
- Clear-vs-blocked accuracy 87.5% [83.6, 91.1]; always 0% scores 76.4%.
- Finds 44 of 72 blocked images; 10 false alarms in 233 clear images.

Notes:
- A result of 0% does not prove the road is clear: 28 of 72 blocked images were missed.
- The dataset stores red and blue swapped. Training corrects this, so normal photos work directly;
  use --dataset-image for images taken from the dataset.
- Only tested on Hurricane Michael images.
