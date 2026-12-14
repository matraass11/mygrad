# MNIST classifier

A small MLP built with mygrad that classifies handwritten digits from [MNIST](https://en.wikipedia.org/wiki/MNIST_database). The published weights get **96.01%** on the 10,000 test images.

| | |
| --- | --- |
| architecture | 784 → 100 → ReLU → 100 → ReLU → 10 |
| loss | cross-entropy |
| optimiser | Adam, learning rate 0.001 |
| batch size | 64 for training, 1000 for testing |
| training | one epoch over the 60,000 training images |
| input | each image flattened to 784 pixels, each set normalised to zero mean and unit variance |

Training takes about six seconds on an Apple M2 and ends up around 96%. The exact number changes a little between runs because the initial weights and batch order are random.

## Building

You need CMake 3.14+ and a C++20 compiler. The example builds the library from the repository root itself, so you don't need to build it separately.

macOS / Linux:

```bash
cd examples/mnist
cmake . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Windows (from an *x64 Native Tools Command Prompt for VS*):

```bat
cd examples\mnist
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -G "NMake Makefiles"
cmake --build build
```

## Getting the weights and the dataset

Neither is in the repo. Both are attached to the [v0.1.0 release](https://github.com/matraass11/mygrad/releases/tag/v0.1.0), and a build target downloads them and checks their checksums:

```bash
cd build
cmake --build . --target fetch-mnist
```

`fetch-mnist` just runs these two targets, which you can also run separately:

| target | size | saved to | needed for |
| --- | --- | --- | --- |
| `fetch-mnist-model` | 1.4 MB | `examples/mnist/model` | `test`, `show` |
| `fetch-mnist-dataset` | 55 MB | `examples/mnist/dataset/` | every mode |

## Running

From inside `build/`:

```bash
./mnist test
```

| mode | what it does |
| --- | --- |
| `train` | trains a new model for one epoch, printing the loss every fifth batch, and saves it to `examples/mnist/model`. **This overwrites the downloaded weights.** |
| `test` | prints the accuracy on the test set, e.g. `test accuracy: 0.9601` |
| `show` | picks five random test images, draws each one in the terminal as ASCII art, and prints the model's prediction below it |

The program looks for its files relative to the current directory, so run it from inside `build/`. If a file is missing, it tells you which one and which fetch target downloads it.

## Code

| file | contents |
| --- | --- |
| [main.cpp](main.cpp) | the model definition and the three modes |
| [src/modelRunner.cpp](src/modelRunner.cpp) | the training and test loops |
| [src/processData.cpp](src/processData.cpp) | reading MNIST's binary file format, and drawing digits in the terminal |
