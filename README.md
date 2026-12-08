# GaussianDog

GaussianDog turns a dog photo into a 3D dog that can walk, dig, and wag its tail. It fits a body to the photo and attaches the dog's coat to the moving mesh using 3D Gaussian splatting.

**[Play with the dog in your browser](https://larrywg.github.io/GaussianDog.github.io/)** · [Watch all 12 animations (43 seconds)](docs/media/gaussian-dog-demo.mp4)

## Preview

<p>
  <img src="docs/images/huawei-tricolor-input.png" alt="Original photo of the seated tricolor dog" width="28%">
  <img src="docs/images/standing-reference.png" alt="Generated standing reference for the same dog" width="28%">
  <img src="docs/images/gaussian-dog-output.png" alt="Final 3D reconstruction of the tricolor dog" width="40%">
</p>

From left to right, the original photo, the standing reference we generated manually, and the animated model shown in the demo.

We built GaussianDog for [Doggin’ Around](https://github.com/DzhanybekZakiriiaev/doggin-around), winner of Huawei’s Fetching Reality Challenge.

## Run the reconstruction

The showcase ran on Ubuntu with a 48 GB NVIDIA RTX A6000. Start with the [setup guide](docs/SETUP.md), then follow the [reconstruction and animation steps](docs/PIPELINE.md). For the example above, use `docs/images/huawei-tricolor-input.png` as the input photo and `docs/images/standing-reference.png` as the standing reference.

For the details behind the demo, see the [results and compute cost](docs/RESULTS.md), [Gaussian binding math](docs/MATH.md), and [research credits, including SMAL-pets](docs/REFERENCES.md).

## License

The original GaussianDog code uses the [MIT license](LICENSE). Third-party models and checkpoints have separate terms. [BITE](https://github.com/runa91/bite_release/blob/master/LICENSE) is for non-commercial scientific research. The showcase images and outputs are included for demonstration and attribution.
