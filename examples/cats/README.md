# Cats — a convolutional variational autoencoder

<p>
  <img src="assets/example1.png" alt="generated cat" width="120"/>
  <img src="assets/example2.png" alt="generated cat" width="120"/>
  <img src="assets/example3.png" alt="generated cat" width="120"/>
  <img src="assets/example4.png" alt="generated cat" width="120"/>
</p>

A variational autoencoder (VAE), built on mygrad, trained on 64×64 photos of cats. A VAE learns to compress an image into a short code and to rebuild the image from that code. Training also pulls the codes towards a standard normal distribution, so decoding a random draw from that distribution yields a new image. The cats above were made that way, by the published decoder from random codes.

## Architecture

The **encoder** takes a 3 × 64 × 64 image through four convolutions with stride 2 — 32, 64, 128, then 256 channels, each followed by ReLU — down to 256 × 4 × 4. A linear layer maps that to 256 numbers: a mean and a log-variance for each of the 128 dimensions of the code.

**`Reparameterize`** draws the 128-number code from the normal distribution those numbers describe, written so that gradients flow back through the draw to the mean and the variance.

The **decoder** maps the code through a linear layer to 256 × 4 × 4, then runs four rounds of 2× upsampling and a 3 × 3 convolution — 128, 64, 32, then 3 channels, with ReLU between them — and ends in a sigmoid that puts every pixel in [0, 1].

mygrad's `Model` is a straight chain of layers, and the VAE's loss needs two points in the middle of it: the encoder's output for the distribution term, the decoder's output for the reconstruction term. So the encoder, the sampling layer and the decoder are three separate pieces, wired together by hand in [src/modelRunner.cpp](src/modelRunner.cpp).

## Training

| | |
| --- | --- |
| loss | squared pixel error summed per image and averaged over the batch, plus the KL divergence of the code's distribution from a standard normal |
| optimiser | Adam, learning rate 0.001 |
| batch size | 64 for training, 512 for validation |
| data | the 29,843 images, shuffled and split 90% training, 10% validation |

The KL term starts at zero weight and ramps up linearly to full weight over the first 20 epochs. Early on, the model learns to reconstruct before it is pushed to keep its codes close to a standard normal. Training runs for at most 75 epochs.

Validation loss is computed after every epoch. Once it has gone more than five epochs without improving, the learning rate is divided by ten at each further epoch; after more than ten, training stops.

Every epoch writes the encoder, the decoder and the optimiser's state to `examples/cats/`, so a stopped run resumes from its last completed epoch with Adam's running averages intact. To start from scratch instead, delete `optimizer_state.bin` and `training_state.txt` there. A finished run writes `newly_trained_encoder.model` and `newly_trained_decoder.model`; it never touches the published `pretrained_*` weights.

## Build

Requires CMake 3.14 or newer and a C++20 compiler. The example pulls the library in from the repository root, so there is nothing to build separately.

macOS and Linux:

```bash
cd examples/cats
cmake . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Windows, from an *x64 Native Tools Command Prompt for VS*:

```bat
cd examples\cats
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -G "NMake Makefiles"
cmake --build build
```

## Download the weights

A fresh clone carries no weights. They live on the [v0.1.0 release](https://github.com/matraass11/mygrad/releases/tag/v0.1.0), and build targets download them and verify their checksums. From inside `build/`:

```bash
cmake --build . --target fetch-cats-decoder
```

| target | size | needed by |
| --- | --- | --- |
| `fetch-cats-decoder` | 14 MB | `generate`, `reconstruct` |
| `fetch-cats-encoder` | 23 MB | `reconstruct` |
| `fetch-cats` | both | |

Generating cats needs the decoder alone — no dataset.

## The dataset

`train` and `reconstruct` need the [Kaggle cat dataset](https://www.kaggle.com/datasets/borhanitrash/cat-dataset). Kaggle requires an account, so it is a manual download rather than a build target. Download the zip, unpack it into `examples/cats/`, and rename the unpacked `cats` folder to `catsData`:

```bash
mv cats catsData
```

The images should then sit at `examples/cats/catsData/Data/cat_0.png` through `cat_29842.png`.

## Run

From inside `build/`:

```bash
./cats generate 5
```

| mode | needs | what it does |
| --- | --- | --- |
| `generate [count]` | decoder | decodes `count` random codes (10 by default, at most 1000) and writes `cat_0.png`, `cat_1.png`, … to `examples/cats/newCats/` |
| `reconstruct` | encoder, decoder, dataset | loads the dataset, passes ten random images through the encoder and decoder, and writes each original and its reconstruction to `examples/cats/testImages/` |
| `train` | dataset | trains both models as described above |

The program finds its files relative to the working directory, so it has to run from inside `build/`. If a file is missing, it names the file and how to get it.

## Code

| file | contents |
| --- | --- |
| [main.cpp](main.cpp) | the encoder and decoder definitions and the three modes |
| [src/modelRunner.cpp](src/modelRunner.cpp) | the training loop, the hand-wired VAE pass, reconstruction and generation |
| [src/processData.cpp](src/processData.cpp) | loading the images in parallel and writing PNGs |
| [external/stb/](external/stb/) | [stb](https://github.com/nothings/stb), vendored, for PNG reading and writing |
