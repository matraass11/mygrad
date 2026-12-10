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

The library depends on nothing beyond the C++ standard library. Catch2 is a test-only dependency, fetched at configure time when the test build is enabled and never linked into the library.

## Examples

Each example builds from its own directory and pulls the library in via `add_subdirectory`.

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

## Architecture

Backprop here is a **sequential layer chain**. A `Model` owns an ordered list of layers: forward feeds each layer's output into the next, and backward walks the same list in reverse. The reverse pass is a straight line through the structures the forward pass just touched — no dynamic computation graph is built and no topological sort runs, which keeps the code readable and the memory behaviour predictable. The trade is that a model is a straight line, so skip connections and weight sharing sit outside this design.

**Tensors own their gradients.** A `Tensor` holds two parallel heap arrays, `data` and `grads`. There is no separate gradient tensor and no `requires_grad` flag — every tensor is ready to receive gradients. Backward *accumulates* into `grads`, so a training step calls `zeroGrad()` first, or gradients compound across batches.

**A thread pool, partitioned over batch rows and images.** `ThreadPool` is a singleton sized once at startup. `LinearLayer`, `Conv2d` and `Adam::step` split their work into `ThreadPool::size()` chunks — over batch rows for a linear layer, over images for a convolution — so the per-sample slices of the output tensor never overlap and need no synchronisation.

**Per-weight-row mutexes.** Parameter gradients are the one place the work collides: every sample contributes to every weight. Each layer guards a `vector<std::mutex>` sized to its output features and locks one row (or one convolution kernel) at a time rather than one lock for the whole tensor, so contention is bounded by the number of features, not the batch size.

**`im2col` lowering.** `Conv2d::forward` lowers the convolution to a matrix multiply: the input is rearranged into a cached `matrixFormInput` with `im2col`, the multiply runs, and `backward` is a direct scatter over the same layout rather than a second matmul.

**`SmallArray` keeps shape math off the heap.** Shape and stride arithmetic runs on a fixed-capacity stack array, `SmallArray<T, N>` (dimensionality limit 10). Reshaping and broadcasting never touch the heap.

**Shapes resolve lazily, per forward.** Layers are built without knowing the batch size. Each forward validates the incoming shape and reallocates the output tensor only when it changes — which is why one model serves training and evaluation batches of different sizes without being rebuilt.

**Serialization.** `Model::save` writes each parameter tensor's raw bytes in parameter order. `load` checks the file size against the model and throws on a mismatch, but a checkpoint carries no shape metadata and no version tag — it is loadable only by a model with the same layers in the same order, compiled with the same `dtype`.

## Benchmarks

> Apple M2 (4 performance + 4 efficiency cores), 16 GB, macOS 26.2. Apple clang 21, `-O3` Release. Median of 20 timed iterations after 3 discarded warm-ups, batch 64 throughout; min–max ranges in [benchmarks/results.md](benchmarks/results.md). Single machine, run by hand — CI compiles the benchmark target but never times it, because shared runners are too noisy to publish numbers from.

```bash
./benchmarks/run.sh > benchmarks/results.md   # builds each configuration, sweeps, writes the tables
```

### im2col vs naive convolution

`Conv2d::forward` lowers the convolution to a matrix multiply. The naive loop it replaced is still in the tree behind the benchmark target, and the harness asserts both produce equal output before timing either. `Conv2d(3, 32, 3, 2, 1)` over `64 × 3 × 64 × 64`:

| forward | median (ms) |
| --- | --- |
| im2col | 8.310 |
| naive | 18.594 |

Thread scaling and a compiler sweep are in [benchmarks/results.md](benchmarks/results.md): the MLP forward goes from 4.476 ms at one thread to 1.184 at four and flattens after, and the convolution from 700 ms to 129 across one to eight threads. The M2's four performance cores are joined by four efficiency cores, which is where the MLP curve bends.

### mygrad vs PyTorch

The same MLP as the MNIST example (784 → 100 → ReLU → 100 → ReLU → 10), matched initialisation and Adam settings, batch 64, synthetic inputs:

| impl | dtype | forward (ms) | full step (ms) |
| --- | --- | --- | --- |
| mygrad | float64 | 1.064 | 2.534 |
| mygrad | float32 | 1.405 | 2.263 |
| PyTorch | float64 | 0.110 | 0.856 |
| PyTorch | float32 | 0.049 | 0.538 |

> PyTorch 2.11.0, BLAS backend Accelerate, 8 threads, interop 1. The PyTorch rows need `pip install -r benchmarks/requirements.txt`.

PyTorch is faster on this workload by a wide margin: roughly 10× on the forward pass and 2.5–3× on the full step. These numbers measure the gap, not its cause. The PyTorch build measured here dispatches through Accelerate, and its kernels carry optimisations that mygrad's hand-written loops do not attempt; how much of the difference that accounts for is not something this benchmark establishes.

One result runs against expectation: mygrad's float32 forward is slower than its float64 (1.405 vs 1.064 ms), while its float32 full step is faster. The forward figures at this size sit close to the measurement floor and their ranges overlap — the effect is recorded, not explained.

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
