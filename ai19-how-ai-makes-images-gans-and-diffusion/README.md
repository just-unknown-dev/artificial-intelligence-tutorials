# AI19 · How AI Makes Images: GANs & Diffusion

Episode 19 of *From a Straight Line to ChatGPT*, the AI series on the Just Known YouTube channel. 64 pixels of pure static. A tiny model we trained for this video guesses the noise, removes a little, 1,000 times, and a 3 appears. Our digit reader read 97.1% of its pictures as the digit asked. Autoencoders, GANs and mode collapse, diffusion, guidance, CLIP, latent diffusion, watermarks. Every number is real output from code you can run.

- The video: https://youtu.be/0QOKnmhAdJI
- The Short: https://youtube.com/shorts/ohrVo3zpoS0
- The series playlist: https://www.youtube.com/playlist?list=PLWWUuGASCorw

## Try it yourself

The hands-on code from the video. Run it from this episode's `code/` folder:

- **`tiny_diffusion.py`**: A tiny diffusion model, trained for this video on 8 x 8 handwritten digits, draws digits from pure static.

  ```
  python tiny_diffusion.py
  ```
  (Needs: pip install torch scikit-learn.)

The photo is scikit-learn's sample image `china.jpg` by danielbuechele on Flickr, CC BY 2.0 (https://creativecommons.org/licenses/by/2.0/), with noise added.

## The files

| File | What it is |
|---|---|
| [`tiny_diffusion.py`](code/tiny_diffusion.py) | The hands-on (above). |
| [`visual_data.py`](code/visual_data.py) | The real numbers behind the episode's pictures. Every model here is a tiny model trained for this video, on our laptop's CPU (one thread), on the 1,797 handwritten digits bundled with scikit-learn (8 x 8 pixels, ink 0-16, UCI, CC BY 4.0). |
| [`china_t0000.png`](code/china_t0000.png) | `china.jpg` at noise step 0 of 1,000, saved by `visual_data.py`. |
| [`china_t0050.png`](code/china_t0050.png) | `china.jpg` at noise step 50 of 1,000, saved by `visual_data.py`. |
| [`china_t0100.png`](code/china_t0100.png) | `china.jpg` at noise step 100 of 1,000, saved by `visual_data.py`. |
| [`china_t0250.png`](code/china_t0250.png) | `china.jpg` at noise step 250 of 1,000, saved by `visual_data.py`. |
| [`china_t0500.png`](code/china_t0500.png) | `china.jpg` at noise step 500 of 1,000, saved by `visual_data.py`. |
| [`china_t0750.png`](code/china_t0750.png) | `china.jpg` at noise step 750 of 1,000, saved by `visual_data.py`. |
| [`china_t1000.png`](code/china_t1000.png) | `china.jpg` at noise step 1000 of 1,000, saved by `visual_data.py`. |
| [`output_diffusion.txt`](code/output_diffusion.txt) | The saved output of `tiny_diffusion.py`, from the run in the video. |
| [`visual_data.txt`](code/visual_data.txt) | The saved output of `visual_data.py`, from the run in the video. |
| [`make_diffusion_data.py`](code/make_diffusion_data.py) | Turned the saved outputs into the video's data file. Not needed to run anything, and it won't run outside the video project. |
