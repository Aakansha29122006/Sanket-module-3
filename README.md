# Road obstruction model (ConvNeXt-Tiny U-Net)

## Status
TRAINED. The current best model is `train/runs/road_model.pt` (122 MB).
It was trained on an RTX 4050 laptop GPU at 512 px with pretrained weights, and replaces the earlier cnet baseline.

## What the model does
Takes one aerial road image (UAV, after a hurricane) and estimates how much of the visible road is blocked:

    blocked % = 100 x blocked road area / visible road area

It answers "no road visible" when it finds almost no road.

## Model
- Architecture: U-Net with a ConvNeXt-Tiny encoder (segmentation_models_pytorch + timm), pretrained on ImageNet.
- Three outputs: road (per pixel), blocked (per road pixel), and "any blockage?" (whole image).
- If the "any blockage?" score is below the threshold tuned on validation, the result is 0%.
- Input: 512 x 512 RGB. Predictions are averaged over 4 flips.
- Training: 30 epochs, batch 8, AdamW, rotation/flip/zoom/colour augmentation, blocked images sampled twice as often.
- Selection: best on the validation split among three seeds, their average, and the previous model. The winner is seed 2.

## Image dataset (RescueNet road subset)
- Source: RescueNet UAV images after Hurricane Michael (Rahnemoonfar et al., Scientific Data 2023), road-only subset mirrored at huggingface.co/datasets/asolodin/rescuenet-roads.
- 2,964 images with pixel masks: 2,809 at 512 x 512 pixels and 155 at 512 x 513.
- Split: train 2,365 | validation 294 | test 305.
- 2,870 images contain road; 680 contain some Road-Blocked pixels.
- Mask values: 0 background, 7 Road-Clear, 8 Road-Blocked.
- 12 training images and 1 validation image that duplicated images in other splits are left out. The test split is unchanged.
- The mirror stores red and blue swapped; training corrects this.

## Files
- labels.csv: per-image pixel counts and blocked %.
- masks.zip: the masks.
- build_images.py: downloads the images as PNG files (only the older scripts need this).
- train/runs/road_model.pt: the current best model. On GitHub it is stored as road_model.pt.part-00 to part-02
  (100 MB file limit); predict_road.py joins the parts automatically on first use.
- train/runs/road_model_results.json: its validation and test scores.
- train/predict_road.py: predict on images.
- train/prepare_cache.py, train_road.py, select_model.py, road_model.py: data preparation, training, model selection, shared code.
- train/runs/*_log.json, *_test.json, *_selection.json: training logs and scores. The weights of the other seeds
  and of the previous model are not on GitHub.
- train/runs/cnet.pt.part-*, cnet_results.json, train_cnet.py, predict.py: the original cnet baseline.

## How to run
Install, then predict from the train folder:

    pip install torch torchvision segmentation-models-pytorch==0.6.0 timm==1.0.32 pyarrow pillow numpy
    python predict_road.py photo.jpg --overlay out

This prints the blocked % and saves a picture with clear road in green and blocked road in red.
Add `--dataset-image` for images taken from the dataset, because the dataset stores red and blue swapped.

To retrain, download the .parquet files from the dataset page linked above, then:

    python prepare_cache.py --parquet <parquet folder> --cache <cache folder>
    python train_road.py --cache <cache folder> --epochs 30 --seed 2

Install the CUDA build of torch from pytorch.org to use the GPU. Training needs about 4.3 GB of GPU memory.

## Results (test split, 305 images)

| Metric | Original cnet | Always 0% | Current model |
|---|---|---|---|
| Blocked % mean absolute error (points, lower is better) | 19.0 | 18.6 | **8.0** |
| Clear vs blocked accuracy | 39.0% | 76.4% | **87.5%** |
| Blocked-road IoU | 0.186 | 0 | **0.461** |
| Road IoU | - | - | **0.764** |
| Precision (flagged as blocked and really blocked) | - | - | **81.5%** (44 of 54) |
| Recall (blocked images found) | - | 0% | **61.1%** (44 of 72) |
| F1 | - | - | **0.698** |

95% ranges for the current model: error 5.4 to 10.9 points, accuracy 83.6% to 91.1%.

Mean error by type of image: clear 2.8, partly blocked 23.5, fully blocked 25.4 points.

Validation split (293 images; used to choose the model, so slightly optimistic): error 6.9 points, accuracy 92.2%, F1 0.80.

## Limitations
- A result of 0% does not prove the road is clear: 28 of 72 blocked test images were missed.
- The % is only a rough guide for partly blocked roads.
- One disaster (Hurricane Michael) and one data source. Results may not transfer to other disasters or to Indian roads.
- The mirror's splits may not match the paper's official split.
- The model learns from flood and debris blockage only. It does not identify what is blocking the road.
- Dataset license: article CC BY 4.0. The dataset's own license on Figshare has not been verified, so check before commercial use.
