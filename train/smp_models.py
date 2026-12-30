import segmentation_models_pytorch as smp
def build(name):
    if name == "effnet": return smp.Unet("efficientnet-b0", encoder_weights=None, classes=3)
    if name == "ynet":   return smp.UnetPlusPlus("resnet34", encoder_weights=None, classes=3)
    if name == "cnet":   return smp.Unet("tu-convnext_tiny", encoder_weights=None, classes=3)
    raise SystemExit(name)
