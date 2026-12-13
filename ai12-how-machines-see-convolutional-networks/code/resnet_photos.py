# AI12 hands-on: a pretrained convolutional network, ResNet-18 (trained on ImageNet's 1,000 classes), looks at two photos.
# It prints its top-5 guesses for each, shows how every stage shrinks the picture and adds channels, and saves its 64
# first-layer filters as an image, filters.png.
# Photos: the two sample photos bundled with scikit-learn (CC BY 2.0), so the only download is the network's weights
# (about 45 MB, once; torchvision caches them).
# Run:  python resnet_photos.py      (needs: pip install torch torchvision scikit-learn pillow)

import torch
from PIL import Image
from sklearn.datasets import load_sample_image
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.utils import save_image

weights = ResNet18_Weights.IMAGENET1K_V1
model = resnet18(weights=weights).eval()
classes = weights.meta["categories"]                     # ImageNet's 1,000 class names
print(f"ResNet-18: {sum(p.numel() for p in model.parameters()):,} knobs, {len(classes):,} classes")

for name in ("china.jpg", "flower.jpg"):
    photo = Image.fromarray(load_sample_image(name))      # 640 x 427 pixels, 3 colors, each 0-255
    x = weights.transforms()(photo).unsqueeze(0)         # resize, crop the center 224 x 224, normalize
    with torch.no_grad():
        probs = model(x).softmax(dim=1)[0]
    top = probs.topk(5)
    print(f"{name}: " + ", ".join(f"{classes[i]} {p:.1%}" for p, i in zip(top.values, top.indices)))

print("input", tuple(x.shape[1:]))                       # (colors, height, width)
with torch.no_grad():                                    # follow the photo through the network's stages
    h = model.relu(model.bn1(model.conv1(x)))            # 64 filters, 7 x 7, stride 2
    print("conv1", tuple(h.shape[1:]))
    h = model.maxpool(h)
    for stage in ("layer1", "layer2", "layer3", "layer4"):
        h = getattr(model, stage)(h)
        print(stage, tuple(h.shape[1:]))                 # (channels, height, width)

filters = model.conv1.weight                             # the first layer: 64 filters, 3 colors, 7 x 7 pixels
save_image(filters, "filters.png", nrow=8, normalize=True, scale_each=True)
print("first-layer filters", tuple(filters.shape), "saved to filters.png")
