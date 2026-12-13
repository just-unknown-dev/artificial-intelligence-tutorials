# AI12 · How Machines See: Convolutional Networks

Episode 12 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. Shift every handwritten digit one pixel, and a flat network falls from 97.3% to 47%; a convolutional network keeps 98%. Convolution by hand, padding, stride, weight sharing, pooling, AlexNet, inside a real ResNet-18, skip connections, transfer learning, and a real attack that makes it see a giant panda. Every number on screen is real output from code you can run.

- The video: https://youtu.be/7pK6agdVnuA
- The Short: https://youtube.com/shorts/7uGn7MkW7dc
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`resnet_photos.py`**: A pretrained convolutional network, ResNet-18 (trained on ImageNet's 1,000 classes), looks at two photos.

  ```
  python resnet_photos.py
  ```
  (Needs: pip install torch torchvision scikit-learn pillow.)

The photos are scikit-learn's sample images, CC BY 2.0 (https://creativecommons.org/licenses/by/2.0/): `china.jpg` by danielbuechele on Flickr. The PNGs here are crops of it.

## The files

| File | What it is |
|---|---|
| [`resnet_photos.py`](code/resnet_photos.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures. |
| [`china_crop224.png`](code/china_crop224.png) | The 224 x 224 crop of `china.jpg` that ResNet-18 sees, saved by `visual_data.py`. |
| [`china_panda224.png`](code/china_panda224.png) | The same crop after the adversarial nudge (ResNet-18 calls it a giant panda), saved by `visual_data.py`. |
| [`filters.png`](code/filters.png) | ResNet-18's 64 first-layer filters, saved by `resnet_photos.py`. |
| [`output_resnet.txt`](code/output_resnet.txt) | The saved output of `resnet_photos.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_vision_data.py`](code/make_vision_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
