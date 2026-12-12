# mygrad

A neural network library written from scratch in C++20, against the standard library alone — its own tensor, backprop, layers, losses, Adam optimiser and thread pool. Correctness is checked, not assumed: every gradient in the codebase is verified against a finite-difference approximation in CI.

![generated cat](examples/cats/assets/example1.png)
![generated cat](examples/cats/assets/example2.png)
![generated cat](examples/cats/assets/example3.png)
![generated cat](examples/cats/assets/example4.png)

## Generate cats

The fastest route from a fresh clone to a result that runs — a pretrained 14 MB decoder, five generated cat images, no dataset:

```bash
git clone https://github.com/matraass11/mygrad.git
cd mygrad
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

cd examples/cats
cmake . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
cd build
cmake --build . --target fetch-cats-decoder   # 14 MB — the only download
./cats generate 5                             # writes five cat_*.png to ../newCats
```

`train` and `reconstruct` need the Kaggle cat dataset and are documented under [Examples](#examples).

## What it is

mygrad is a neural network library written from scratch. The tensor, the backprop, the parallelism and the training loop are all implemented here, not imported — the point is the machinery. Two end-to-end examples exercise the whole stack:

- **MNIST** — a three-layer perceptron (784 → 100 → ReLU → 100 → ReLU → 10) trained with Adam, reaching about **96%** test accuracy after a single epoch.
- **Cats** — a convolutional variational autoencoder (a hand-wired encoder/decoder pair) that generates 64×64 cat images.

The library depends on nothing beyond the C++ standard library. Catch2 is a test-only dependency, fetched at configure time when the test build is enabled and never linked into the library. The cats example vendors [stb](https://github.com/nothings/stb) to read and write PNGs; the library itself does not use it.

### Using the library

A project pulls mygrad in from source, the same way both examples do:

```cmake
add_subdirectory(path/to/mygrad mygrad_build EXCLUDE_FROM_ALL)
target_link_libraries(yourTarget PRIVATE mygrad)
```

A model is a list of layers, and a training step is forward, loss, backward, step:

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
loss.backward();     // seeds the gradient at the logits
model.backward();    // walks the layers in reverse
optim.step();
model.zeroGrad();    // backward accumulates into grads: clear them before the next batch

// inference: the predicted class of each row
Tensor predictions = model.forward(images).argmax(1);

model.save("classifier.model");
```

`model.parameters` lists every trainable tensor, and `Adam` updates them in place. `forward` returns a reference to the last layer's output, which the model owns and overwrites on the next call. `backward` is valid only directly after the forward it belongs to — [Architecture](#architecture) explains why.

The building blocks:

| | |
| --- | --- |
| layers | `LinearLayer(in, out)`, `Conv2d(inChannels, outChannels, kernelSize, stride, padding)`, `MaxPool2d(kernelSize)`, `Upsample(factor)`, `Reshape(dims, freeDimension)`, `ReLU()`, `Sigmoid()`, `Reparameterize()` |
| losses | `CrossEntropyLoss`, `MSEloss("sum" or "mean")`, `KLdivWithStandardNormal` |
| optimiser | `Adam(parameters, learningRate, beta1, beta2, epsilon, weightDecay)` |
| tensors | `Tensor::zeros(dims)`, `Tensor(values, dims)`, element access with `at({i, j})`, raw buffers `data` and `grads` |

The full MNIST loop, with shuffling and batching, is in [examples/mnist/src/modelRunner.cpp](examples/mnist/src/modelRunner.cpp). The VAE, which wires two models and two losses together by hand, is in [examples/cats/src/modelRunner.cpp](examples/cats/src/modelRunner.cpp).

## Examples

Each example builds from its own directory and pulls the library in via `add_subdirectory`. Each has its own README with the architecture, the training setup and every mode: [MNIST](examples/mnist/README.md), [cats](examples/cats/README.md).

### MNIST — `examples/mnist`

Three-layer perceptron, Adam at `lr=0.001`, batch 64:

```bash
cd examples/mnist && cmake . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
cd build
cmake --build . --target fetch-mnist   # classifier weights + dataset
./mnist train                          # then test, or show
```

### Cats — `examples/cats`

Convolutional VAE, encoder and decoder as two separate models with the reparameterization wired by hand between them. `generate` is the headline demo; `train` and `reconstruct` need the Kaggle cat dataset.

```bash
cd examples/cats && cmake . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
cd build
cmake --build . --target fetch-cats   # encoder + decoder
./cats generate 5                     # or reconstruct, or train
```

## Architecture

Backprop here is a **sequential layer chain**. A `Model` owns an ordered list of layers: forward feeds each layer's output into the next, and backward walks the same list in reverse. The reverse pass is a straight line through the structures the forward pass just touched — no dynamic computation graph is built and no topological sort runs, which keeps the code readable and the memory behaviour predictable. The trade is that a model is a straight line, so skip connections and weight sharing sit outside this design.

**Tensors own their gradients.** A `Tensor` holds two parallel heap arrays, `data` and `grads`. There is no separate gradient tensor and no `requires_grad` flag — every tensor is ready to receive gradients. Backward *accumulates* into `grads`, so a training step calls `zeroGrad()` first, or gradients compound across batches.

**A thread pool, partitioned over batch rows and images.** `ThreadPool` is a singleton sized once at startup. `LinearLayer`, `Conv2d` and `Adam::step` split their work into `ThreadPool::size()` chunks — over batch rows for a linear layer, over images for a convolution — so the per-sample slices of the output tensor never overlap and need no synchronisation.

**Per-weight-row mutexes.** Parameter gradients are the one place the work collides: every sample contributes to every weight. Each layer guards a `vector<std::mutex>` sized to its output features and locks one row (or one convolution kernel) at a time rather than one lock for the whole tensor, so contention is bounded by the number of features, not the batch size.

**`im2col` lowering.** `Conv2d::forward` lowers the convolution to a matrix multiply: the input is rearranged into a cached `matrixFormInput` with `im2col`, the multiply runs, and `backward` is a direct scatter over the same layout rather than a second matmul.

**`SmallArray` keeps shape math off the heap.** Shape and stride arithmetic runs on a fixed-capacity stack array, `SmallArray<T, N>` (dimensionality limit 10). Reshaping and broadcasting never touch the heap.

**Shapes resolve lazily, per forward.** Layers are built without knowing the batch size. Each forward validates the incoming shape and reallocates the output tensor only when it changes — which is why one model serves training and evaluation batches of different sizes without being rebuilt.

**Serialization.** `Model::save` writes each parameter tensor's raw bytes in parameter order. `load` checks the file size against the model and throws on a mismatch, but a checkpoint carries no shape metadata and no version tag — it is loadable only by a model with the same layers in the same order, compiled with the same `dtype`.

## Build

The library alone:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Release is the build that matters: Debug turns on the bounds and shape checks in `Tensor::at` and each layer's `backward` (via `#ifndef NDEBUG`), which exist to catch bugs, not to be fast.

### Tests

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMYGRAD_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

The suite is a **gradient check**: for every layer and loss, the analytic gradients from `backward` are compared against a central-difference approximation. It runs twice — once at one thread and once at `hardware_concurrency()` — so the parallel gradient accumulation is exercised, not just the sequential path.

## CI

[![CI](https://github.com/matraass11/mygrad/actions/workflows/ci.yml/badge.svg)](https://github.com/matraass11/mygrad/actions/workflows/ci.yml)

A four-job matrix — gcc and clang, each in Debug and Release — builds the library, runs the gradient-check suite at both thread counts, and builds both examples. A separate job does the same on Windows with MSVC. Every target compiles with `-Wall -Wextra -Wshadow`; CI adds `-Werror` (`-DMYGRAD_WARNINGS_AS_ERRORS=ON`), which the default build leaves off so a newer compiler than this was written against can't fail a consumer's build on a new warning. A second workflow runs the examples end to end on a schedule, regenerating the MNIST accuracy figure and the cat images so a silent regression can't hide behind a green exit code.

Two further jobs rebuild the suite under sanitizers and run it again: one under AddressSanitizer with UndefinedBehaviorSanitizer, one under ThreadSanitizer. They are what reads the hand-written synchronisation — the thread pool and the per-row mutexes guarding the parameter gradients — rather than only checking that it produced the right numbers on that run. Both are reproducible locally through a single flag:

```bash
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DMYGRAD_BUILD_TESTS=ON -DMYGRAD_SANITIZER=thread
cmake --build build-tsan && ctest --test-dir build-tsan --output-on-failure
```

## License

[MIT](LICENSE)
