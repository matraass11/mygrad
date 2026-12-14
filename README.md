# mygrad

A small neural network library I wrote from scratch in C++20, using only the standard library. It has its own tensor type, backprop, layers, losses, an Adam optimiser and a thread pool. I started it to learn how to use c++ and how tensor operations work at the memory level, and kept going until it could train a VAE that generates cats.

![generated cat](examples/cats/assets/example1.png)
![generated cat](examples/cats/assets/example2.png)
![generated cat](examples/cats/assets/example3.png)
![generated cat](examples/cats/assets/example4.png)

## Quick start: generate some cats

This needs only the pretrained decoder (14 MB) and no dataset:

```bash
git clone https://github.com/matraass11/mygrad.git
cd mygrad
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

cd examples/cats
cmake . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
cd build
cmake --build . --target fetch-cats-decoder   # downloads the decoder weights
./cats generate 5                             # writes cat_0.png ... cat_4.png to ../newCats
```

Training and reconstruction need the Kaggle cat dataset, see the [cats README](examples/cats/README.md).

## What's in here

The library itself is in `include/mygrad` and `src`. There are two examples that use it:

- **MNIST**: a small MLP (784 → 100 → ReLU → 100 → ReLU → 10) trained with Adam. It gets about 96% test accuracy after one epoch.
- **Cats**: a convolutional variational autoencoder that generates 64×64 cat images.

The library has no dependencies besides the standard library. The tests use Catch2, which CMake downloads only if you turn the tests on. The cats example uses [stb](https://github.com/nothings/stb) (vendored) to read and write PNGs.

### Using the library

You add it to a CMake project from source, the same way the examples do:

```cmake
add_subdirectory(path/to/mygrad mygrad_build EXCLUDE_FROM_ALL)
target_link_libraries(yourTarget PRIVATE mygrad)
```

A model is a list of layers. A training step is forward, loss, backward, optimiser step:

```cpp
#include "mygrad/mygrad.hpp"
using namespace mygrad;

Model model(
    LinearLayer(784, 100), ReLU(),
    LinearLayer(100, 100), ReLU(),
    LinearLayer(100, 10)
);
CrossEntropyLoss loss;
Adam optim(model.parameters, 0.001);

Tensor images = Tensor::zeros({64, 784});   // a batch: one flattened image per row
Tensor labels = Tensor::zeros({64});        // one class index per image

// one training step
Tensor& logits = model.forward(images);
dtype batchLoss = loss(logits, labels);
loss.backward();     // starts the gradient at the logits
model.backward();    // goes through the layers in reverse
optim.step();
model.zeroGrad();    // gradients accumulate, so clear them before the next batch

// inference: predicted class for each row
Tensor predictions = model.forward(images).argmax(1);

model.save("classifier.model");
```

A few things to know:

- `model.parameters` is the list of all trainable tensors, and `Adam` updates them in place.
- `forward` returns a reference to the last layer's output. The model owns that tensor and overwrites it on the next call.
- `backward` only works right after the `forward` it belongs to. The [How it works](#how-it-works) section explains why.

What's available:

| | |
| --- | --- |
| layers | `LinearLayer(in, out)`, `Conv2d(inChannels, outChannels, kernelSize, stride, padding)`, `MaxPool2d(kernelSize)`, `Upsample(factor)`, `Reshape(dims, freeDimension)`, `ReLU()`, `Sigmoid()`, `Reparameterize()` |
| losses | `CrossEntropyLoss`, `MSEloss("sum" or "mean")`, `KLdivWithStandardNormal` |
| optimiser | `Adam(parameters, learningRate, beta1, beta2, epsilon, weightDecay)` |
| tensors | `Tensor::zeros(dims)`, `Tensor(values, dims)`, element access with `at({i, j})`, raw buffers `data` and `grads` |

The full MNIST training loop, with shuffling and batching, is in [examples/mnist/src/modelRunner.cpp](examples/mnist/src/modelRunner.cpp). The VAE, where two models and two losses are connected by hand, is in [examples/cats/src/modelRunner.cpp](examples/cats/src/modelRunner.cpp).

## Examples

Each example is built from its own directory and pulls in the library with `add_subdirectory`. Both have their own README with more detail: [MNIST](examples/mnist/README.md), [cats](examples/cats/README.md).

MNIST:

```bash
cd examples/mnist && cmake . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
cd build
cmake --build . --target fetch-mnist   # weights + dataset
./mnist train                          # or test, or show
```

Cats:

```bash
cd examples/cats && cmake . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
cd build
cmake --build . --target fetch-cats   # encoder + decoder
./cats generate 5                     # or reconstruct, or train
```

## How it works

### Backprop

There is no computation graph. A `Model` keeps its layers in order: `forward` passes each layer's output to the next one, and `backward` goes through the same list in reverse. This kept the code simple, but it also means a model has to be a straight line. Skip connections and weight sharing aren't supported.

### Gradients

A `Tensor` has two arrays of the same size, `data` and `grads`. There's no separate gradient tensor and no `requires_grad` flag. `backward` adds into `grads` instead of overwriting them, so you have to call `zeroGrad()` every step.

### Threading

`ThreadPool` is a singleton created once at startup. `LinearLayer`, `Conv2d` and `Adam::step` split their work into one chunk per thread. Linear layers split over batch rows and convolutions over images, so each thread writes to its own part of the output and no locking is needed there.

### Locking

Parameter gradients are where threads do collide, because every sample contributes to every weight. Each layer has one mutex per output feature (per weight row, or per kernel in a convolution), and a thread only locks the row it is writing to.

### Convolution

`Conv2d::forward` rearranges the input into a matrix (`im2col`) and then does a matrix multiply. `backward` doesn't use a matmul; it loops over the same layout and scatters the gradients back.

On my M2 this made the forward pass about twice as fast as my first naive version (8.3 ms vs 18.6 ms for a batch of 64 images).

### Shape storage

Shapes and strides are stored in `SmallArray<T, N>`, a fixed-size array on the stack (at most 10 dimensions), so reshaping never allocates.

### Shape checks

Layers don't know the batch size when they are created. Each `forward` checks the input shape and reallocates the output only if the shape changed, so the same model can train on batches of 64 and evaluate on batches of 1000.

### Saving and loading

`Model::save` writes the raw bytes of each parameter tensor in order. `load` throws if the file size doesn't match the model, but the file has no shapes or version number in it. So a checkpoint only loads into a model with the same layers in the same order, built with the same `dtype`.

## Building

The library alone:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Use Release. Debug builds turn on bounds and shape checks in `Tensor::at` and in each layer's `backward`, which makes training much slower.

### Tests

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMYGRAD_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

The main tests are gradient checks: for every layer and loss, the gradients from `backward` are compared with a numerical estimate (central differences). The suite runs twice, once with one thread and once with all of them, so the multithreaded gradient accumulation gets tested too.

## CI

[![CI](https://github.com/matraass11/mygrad/actions/workflows/ci.yml/badge.svg)](https://github.com/matraass11/mygrad/actions/workflows/ci.yml)

CI builds the library, runs the tests and builds both examples with gcc and clang, in Debug and Release, plus a Release build on Windows with MSVC. Everything compiles with `-Wall -Wextra -Wshadow`, and CI also adds `-Werror`. Two more jobs run the tests under sanitizers: one with AddressSanitizer and UndefinedBehaviorSanitizer, one with ThreadSanitizer. The normal tests only check that the numbers come out right, and a data race in the thread pool or the gradient locks could still give the right numbers on a lucky run. A separate weekly workflow downloads the published weights and runs both examples end to end.

To run ThreadSanitizer locally:

```bash
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DMYGRAD_BUILD_TESTS=ON -DMYGRAD_SANITIZER=thread
cmake --build build-tsan && ctest --test-dir build-tsan --output-on-failure
```

## License

[MIT](LICENSE)
