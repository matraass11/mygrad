# MNIST classifier

A three-layer perceptron, built on mygrad, that classifies the handwritten digits of the [MNIST](https://en.wikipedia.org/wiki/MNIST_database) dataset. The published weights score **96.01%** on the 10,000 test images.

| | |
| --- | --- |
| architecture | 784 → 100 → ReLU → 100 → ReLU → 10 |
| loss | cross-entropy |
| optimiser | Adam, learning rate 0.001 |
| batch size | 64 for training, 1000 for testing |
| training | one pass over the 60,000 training images |
| input | each image flattened to 784 pixels; each set standardised to zero mean and unit variance |

A training run takes about six seconds on an Apple M2 and lands near 96%; the exact figure moves by a few hundredths between runs, because the initial weights and the batch order are random.

## Build

Requires CMake 3.14 or newer and a C++20 compiler. The example pulls the library in from the repository root, so there is nothing to build separately.

macOS and Linux:

```bash
cd examples/mnist
cmake . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Windows, from an *x64 Native Tools Command Prompt for VS*:

```bat
cd examples\mnist
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -G "NMake Makefiles"
cmake --build build
```

## Download the weights and the dataset

A fresh clone carries neither. Both live on the [v0.1.0 release](https://github.com/matraass11/mygrad/releases/tag/v0.1.0), and a build target downloads them and verifies their checksums:

```bash
cd build
cmake --build . --target fetch-mnist
```

`fetch-mnist` runs two targets, which also work on their own:

| target | size | lands in | needed by |
| --- | --- | --- | --- |
| `fetch-mnist-model` | 1.4 MB | `examples/mnist/model` | `test`, `show` |
| `fetch-mnist-dataset` | 55 MB | `examples/mnist/dataset/` | every mode |

## Run

From inside `build/`:

```bash
./mnist test
```

| mode | what it does |
| --- | --- |
| `train` | trains a fresh model for one epoch, printing the loss every fifth batch, and writes the weights to `examples/mnist/model` — **replacing the downloaded weights** |
| `test` | prints the accuracy over the test set: `test accuracy: 0.9601` |
| `show` | picks five random test images, draws each in the terminal as ASCII art, and prints the model's prediction under it |

The program finds its files relative to the working directory, so it has to run from inside `build/`. If a file is missing, it names the file and the fetch target that downloads it.

## Code

| file | contents |
| --- | --- |
| [main.cpp](main.cpp) | the model definition and the three modes |
| [src/modelRunner.cpp](src/modelRunner.cpp) | the training and test loops |
| [src/processData.cpp](src/processData.cpp) | the reader for MNIST's binary file format, and the terminal drawing |
