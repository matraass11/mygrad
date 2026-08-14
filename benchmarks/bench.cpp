// mygrad benchmark harness (ticket 011).
//
// Modes: mlp | conv | im2col. Each mode prints one tab-separated row to stdout
// and a disclosure block to stderr; run.sh owns the sweep, the compiler
// comparison and the markdown assembly.
//
// Method (ticket 004): 3 warm-ups discarded, then 20 timed iterations, median
// reported with a min-max range. Synthetic inputs seeded with mygrad::setSeed
// so a run on a fresh clone is reproducible. No thread pinning (macOS has no
// pthread_setaffinity_np). Release only.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "mygrad/mygrad.hpp"

using namespace mygrad;

#ifndef MYGRAD_COMMIT_SHA
#define MYGRAD_COMMIT_SHA "unknown"
#endif

namespace {

std::string compilerName() {
#if defined(__clang__)
    return "Apple clang " + std::to_string(__clang_major__) + "." +
           std::to_string(__clang_minor__) + "." + std::to_string(__clang_patchlevel__);
#elif defined(__GNUC__)
    return "g++ " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__) + "." +
           std::to_string(__GNUC_PATCHLEVEL__);
#else
    return "unknown compiler";
#endif
}

std::string dtypeName() {
#ifdef MYGRAD_SINGLE_PRECISION
    return "float32";
#else
    return "float64";
#endif
}

void printDisclosure() {
    std::cerr << "mygrad benchmark harness\n"
              << "Apple M2, 8 logical cores (4 performance + 4 efficiency), 16 GB, macOS 26.2\n"
              << compilerName() << ", -O3 Release, dtype " << dtypeName()
              << ", commit " << MYGRAD_COMMIT_SHA << "\n"
              << "3 warm-ups discarded, 20 timed, median (ms) with min-max range; no thread pinning\n";
}

struct Timing {
    double medianMs;
    double minMs;
    double maxMs;
};

template <typename Fn>
Timing timeOnce(Fn&& fn) {
    fn();
    fn();
    fn();

    std::vector<double> samples;
    samples.reserve(20);
    for (int i = 0; i < 20; i++) {
        const auto start = std::chrono::steady_clock::now();
        fn();
        const auto end = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }

    std::sort(samples.begin(), samples.end());
    const double median = (samples[9] + samples[10]) / 2.0;
    return {median, samples.front(), samples.back()};
}

// mode \t threads \t forwardMedian \t forwardMin \t forwardMax
//              \t fullStepMedian \t fullStepMin \t fullStepMax
void printRow(const char* mode, const Timing& forward, const Timing& fullStep) {
    std::cout << std::fixed << std::setprecision(3)
              << mode << '\t' << ThreadPool::size()
              << '\t' << forward.medianMs << '\t' << forward.minMs << '\t' << forward.maxMs
              << '\t' << fullStep.medianMs << '\t' << fullStep.minMs << '\t' << fullStep.maxMs
              << '\n';
}

} // namespace

static void runMlp() {
    setSeed(0);
    constexpr size_t batch = 64, inFeatures = 784, hidden = 100, classes = 10;

    Model model(
        LinearLayer(inFeatures, hidden), ReLU(),
        LinearLayer(hidden, hidden), ReLU(),
        LinearLayer(hidden, classes));

    Tensor input(normDistVector(batch * inFeatures), {batch, inFeatures});
    std::vector<dtype> labelData(batch);
    for (size_t i = 0; i < batch; i++) labelData[i] = static_cast<dtype>(i % classes);
    Tensor labels(labelData, {batch});

    CrossEntropyLoss loss;
    Adam optim(model.parameters, 0.001);

    const Timing forward = timeOnce([&] { model.forward(input); });
    const Timing fullStep = timeOnce([&] {
        model.zeroGrad();
        Tensor& output = model.forward(input);
        loss(output, labels);
        loss.backward();
        model.backward();
        optim.step();
    });

    printRow("mlp", forward, fullStep);
}

static void runConv() {
    setSeed(0);
    constexpr size_t batch = 64;

    Model model(
        Conv2d(3, 32, 3, 2, 1), ReLU(),
        Conv2d(32, 64, 3, 2, 1), ReLU(),
        Conv2d(64, 128, 3, 2, 1), ReLU(),
        Conv2d(128, 256, 3, 2, 1), ReLU());

    Tensor input(normDistVector(batch * 3 * 64 * 64), {batch, 3, 64, 64});
    Tensor labels(normDistVector(batch * 256 * 4 * 4), {batch, 256, 4, 4});

    MSEloss loss("mean");
    Adam optim(model.parameters, 0.001);

    const Timing forward = timeOnce([&] { model.forward(input); });
    const Timing fullStep = timeOnce([&] {
        model.zeroGrad();
        Tensor& output = model.forward(input);
        loss(output, labels);
        loss.backward();
        model.backward();
        optim.step();
    });

    printRow("conv", forward, fullStep);
}

static void runIm2col() {
    setSeed(0);
    constexpr size_t batch = 64;

    Conv2d conv(3, 32, 3, 2, 1);
    Tensor input(normDistVector(batch * 3 * 64 * 64), {batch, 3, 64, 64});

    // Both forwards must agree before any timing is worth reading.
    conv.forward(input);
    const std::vector<dtype> im2colOutput(conv.outputTensor.data.get(),
                                          conv.outputTensor.data.get() + conv.outputTensor.length);

    conv.forwardNaive(input);
    dtype maxAbsDiff = 0;
    for (size_t i = 0; i < im2colOutput.size(); i++) {
        maxAbsDiff = std::max(maxAbsDiff, std::fabs(im2colOutput[i] - conv.outputTensor.data[i]));
    }
    if (maxAbsDiff > 1e-4) {
        std::cerr << "im2col and naive forwards disagree: max abs diff " << maxAbsDiff << "\n";
        std::exit(1);
    }

    const Timing im2colTime = timeOnce([&] { conv.forward(input); });
    const Timing naiveTime = timeOnce([&] { conv.forwardNaive(input); });

    std::cout << std::fixed << std::setprecision(3)
              << "im2col" << '\t' << ThreadPool::size()
              << '\t' << im2colTime.medianMs << '\t' << im2colTime.minMs << '\t' << im2colTime.maxMs
              << '\t' << naiveTime.medianMs << '\t' << naiveTime.minMs << '\t' << naiveTime.maxMs
              << '\n';
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <mlp|conv|im2col>\n";
        return 1;
    }

    printDisclosure();

    const std::string mode = argv[1];
    if (mode == "mlp") runMlp();
    else if (mode == "conv") runConv();
    else if (mode == "im2col") runIm2col();
    else {
        std::cerr << "unknown mode: " << mode << "\n";
        return 1;
    }
    return 0;
}
