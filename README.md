# mygrad

A small neural network library I wrote from scratch in C++20, using only the standard library. It has its own tensor type, backprop, layers, losses, an Adam optimiser and a thread pool. I started it because I wanted to generate images of cats, and to learn C++ and how tensor operations work at the memory level.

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

The library has no dependencies besides the standard library. The cats example uses [stb](https://github.com/nothings/stb) (vendored) to read and write PNGs.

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
- `backward` only works right after the `forward` it belongs to. The [How it works today](#how-it-works-today) section explains why.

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

## How I built it

I initially just wanted to generate images of cats, and that's how I ended up writing a VAE, along with everything underneath it: tensors, backprop, layers, an optimiser and a thread pool. I rewrote the core twice and spent most of August 2025 making training fast.

### Design

The first version worked on single numbers. A `Value` class held a number and pointers to the values it was computed from, and backprop walked back through those pointers. Then I moved to tensors with a matrix multiply that knew its own backward.

In July I rewrote it around layers. Each layer has a `forward` and a `backward`, and a model calls them in order and then in reverse. Tensors own their memory through `unique_ptr`. This is still the design today. It keeps the code simple, but a model has to be a straight line, so skip connections and shared weights aren't supported.

### The layer container

At first `Model` was hardcoded: three `LinearLayer` members and two `ReLU` members, sized by `#define`s, with the list of parameters written out by hand. Now the layers are constructor arguments:

```cpp
Model model(LinearLayer(784, 100), ReLU(), LinearLayer(100, 10));
```

The constructor is a variadic template. A fold expression, `(add(std::move(layers)), ...)`, moves each layer into a `std::unique_ptr<Layer>` with `std::make_unique`. After that the model only sees a `vector<unique_ptr<Layer>>` and doesn't need to know which layer types it was given. It collects the parameters by calling each layer's virtual `parameterTensors()`. The class is `LayersContainer` in [include/mygrad/model.hpp](include/mygrad/model.hpp).

### Making it fast

At the start of August one epoch of MNIST took about 20 minutes on my M2 MacBook Air. By September it took about 3 seconds.

**Threads.** I split the rows of each batch across threads with `std::async`, so every thread computes its own rows of the output. That made training 2.9 times faster.

**Transposed weights.** I stored the weights transposed, so each dot product reads two contiguous rows of memory. That made it 2.2 times faster.

**`transform_reduce`.** I replaced my hand-written dot product loop with `std::transform_reduce` and compiled with `-march=native`, which lets the compiler use every instruction my CPU has. That made it 1.6 times faster.

**`SmallArray`.** Shapes and indices were `std::vector`s, so every `at({i, j})` allocated a vector on the heap just to read one number. I wrote `SmallArray`, a fixed-size array on the stack. That was the biggest step: 5.5 times faster.

**Manual indexing.** In linear backward I replaced `at()` calls with index arithmetic on the raw arrays. That made it 3.9 times faster.

**Two loops in linear backward.** Linear backward computes two things: the gradient for the input and the gradient for the weights. I first did both in one loop, then split it into two. My guess was that each loop reads and writes fewer arrays at once, which is easier on the cache and easier for the compiler to vectorise. It came out slightly faster.

**im2col.** My first convolution was a direct loop over images, output channels and positions. im2col copies every patch the kernel will see into one row of a big matrix, so the whole convolution becomes a matrix multiply. The result of a matrix multiply is a matrix, while the next layer expects images, so each dot product is written straight to its `{image, channel, row, col}` position in the output. This made the forward pass of the cats encoder about 2.3 times faster. Backward is still a loop that scatters gradients back.

**The thread pool.** Starting a thread costs a system call, so starting new threads on every call seemed wasteful. I wrote a `ThreadPool` that starts its threads once and hands them jobs. I expected it to beat `std::async`, but it was about as fast. I kept it, and moving Adam onto it made training another 1.6 times faster.

### Data races

Linear backward splits the batch across threads, and every sample adds into every weight's gradient. At first the threads did that with no lock, so some additions overwrote each other and were lost. I gave each weight row its own mutex, and each output channel in convolution backward.

The racy version had trained just as well, judging by the loss going down. My guess was that the lost updates acted like random noise, a bit like regularization. Measured later, the race made the gradients wrong by 15 to 25% on every step, yet test accuracy after one epoch stayed the same: 95.8% with the race and 96.0% without. One possible reason is Adam, which divides each update by a running average of the gradient's size, so a gradient that is a bit too short changes its steps very little.

### The VAE

I started with a plain autoencoder: one network squeezes an image into a few numbers, and a second one rebuilds the image from them. It rebuilt cats well, but it couldn't make new ones. When I tried to generate from it, I always got the same single average-looking cat, with no variety.

A VAE fixes that. Its encoder outputs a mean and a variance for each latent number instead of a single value, and training keeps those distributions close to a standard normal. After training, any sample from a standard normal decodes into a different cat.

The hard part was fitting a VAE into a library where a model is a straight line. The encoder's output gets sampled, which is random, and the gradient still has to pass through the sample. The usual trick is to compute the sample as `mean + ε · std`, where ε is random noise, and to remember ε for the backward pass. The loss also has two parts: how well the image was rebuilt, and a KL divergence term that keeps the distributions close to a standard normal. Neither of those fits in a single `Model`.

So the VAE is two `Model`s, an encoder and a decoder, with a `Reparameterize` layer and a `KLdivWithStandardNormal` loss between them. The training step wires them together by hand in [examples/cats/src/modelRunner.cpp](examples/cats/src/modelRunner.cpp). Training lowers the learning rate when the validation loss stalls and stops early when it stops improving. The cats at the top of this page come from that model.

### How it works today

- **Gradients live in the tensor.** A `Tensor` has two arrays of the same size, `data` and `grads`. There's no separate gradient tensor and no `requires_grad` flag. `backward` adds into `grads` instead of overwriting them, so you have to call `zeroGrad()` every step.
- **Backward needs its forward.** Each layer remembers a pointer to the input of its last `forward` and writes the input's gradients through it. That's why `backward` only works right after the `forward` it belongs to.
- **Shapes are checked on every forward.** Layers don't know the batch size when they are created. Each `forward` checks the input shape and reallocates the output only if the shape changed, so the same model can train on batches of 64 and evaluate on batches of 1000.
- **Threads.** `ThreadPool` is a singleton created once at startup. `LinearLayer`, `Conv2d` and `Adam::step` split their work into one chunk per thread. Linear layers split over batch rows. Convolution splits forward over output channels and backward over images. Either way, each thread writes to its own part of the output.
- **Locks.** Parameter gradients are where threads collide. Each layer has one mutex per weight row, or per output channel in a convolution, and a thread only locks the row it is writing to.
- **Saving and loading.** `Model::save` writes the raw bytes of each parameter tensor in order. `load` throws if the file size doesn't match the model, but the file has no shapes or version number in it. So a checkpoint only loads into a model with the same layers in the same order.

## Building

The library alone:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Use Release. Debug builds turn on bounds and shape checks in `Tensor::at` and in each layer's `backward`, which makes training much slower.

## License

[MIT](LICENSE)
