#include <iostream>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include "mygrad/optim.hpp"
#include "mygrad/threadPool.hpp"

namespace mygrad {

Adam::Adam(const std::vector<Tensor*>& parameters, dtype learningRate, 
           dtype beta1, dtype beta2, dtype epsilon, dtype weightDecay) :

        learningRate(learningRate), beta1(beta1), beta2(beta2), 
        epsilon(epsilon), weightDecay(weightDecay), paramsAndGrads() {

            paramsAndGrads.reserve(sizeOfParamsAndGradsFromParameters(parameters));
            for (const Tensor* const param : parameters) {
                for (size_t i = 0; i < param->length; i++) {
                    paramsAndGrads.push_back( dataAndGrads( param->data[i], param->grads[i] ) );
                }
            }
        }

void Adam::step() {
    stepsMade++;

    const size_t threads_n = ThreadPool::size();
    const size_t chunkSize = std::ceil(paramsAndGrads.size() / (double) threads_n);
    for (size_t t=0; t < threads_n; t++) {
        size_t start = chunkSize * t, end = std::min(start+chunkSize, paramsAndGrads.size()); 
        ThreadPool::push([this, start, end] {
            for (size_t i = start; i < end; i++) {
                dtype& data = paramsAndGrads[i].data, &grad = paramsAndGrads[i].grad;
                dtype& gradRunAvg = paramsAndGrads[i].gradRunAvg, &gradSqRunAvg = paramsAndGrads[i].gradSqRunAvg;
                grad += weightDecay*data;
                gradRunAvg = ( beta1*gradRunAvg + (1 - beta1)*grad );
                gradSqRunAvg = ( beta2*gradSqRunAvg + (1 - beta2)*grad*grad );

                dtype gradRunAvgCorrected = gradRunAvg / (1 - std::pow(beta1, stepsMade));
                dtype gradSqRunAvgCorrected = gradSqRunAvg / (1 - std::pow(beta2, stepsMade));

                data -= learningRate*gradRunAvgCorrected / (std::sqrt(gradSqRunAvgCorrected) + epsilon);
            }
        });
    }
    ThreadPool::waitUntilDone();
}

void Adam::save(const std::string& filename) const {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) throw std::runtime_error("failed to open file " + filename);

    file.write(reinterpret_cast<const char*>(&stepsMade), sizeof(stepsMade));
    const dtype hyperparameters[5] = {learningRate, beta1, beta2, epsilon, weightDecay};
    file.write(reinterpret_cast<const char*>(hyperparameters), sizeof(hyperparameters));

    for (const dataAndGrads& param : paramsAndGrads) {
        file.write(reinterpret_cast<const char*>(&param.gradRunAvg), sizeof(dtype));
        file.write(reinterpret_cast<const char*>(&param.gradSqRunAvg), sizeof(dtype));
    }
}

size_t Adam::checkpointSize() const {
    return sizeof(stepsMade) + 5 * sizeof(dtype) + 2 * paramsAndGrads.size() * sizeof(dtype);
}

void Adam::load(const std::string& filename) {
    // the state carries no parameter count, so the file size is the only thing
    // that can catch moments belonging to some other architecture
    std::error_code errorCode;
    const std::uintmax_t sizeOnDisk = std::filesystem::file_size(filename, errorCode);
    if (errorCode) throw std::runtime_error("failed to read the size of file " + filename);

    const size_t expectedSize = checkpointSize();
    if (sizeOnDisk != expectedSize) {
        std::cout << "this optimizer wants " << expectedSize << " bytes, " << filename << " holds " << sizeOnDisk << "\n";
        throw std::runtime_error("optimizer state does not fit this model");
    }

    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) throw std::runtime_error("failed to open file " + filename);

    int savedSteps = 0;
    file.read(reinterpret_cast<char*>(&savedSteps), sizeof(savedSteps));
    dtype savedHyperparameters[5];
    file.read(reinterpret_cast<char*>(savedHyperparameters), sizeof(savedHyperparameters));

    if (savedHyperparameters[1] != beta1 || savedHyperparameters[2] != beta2 ||
        savedHyperparameters[3] != epsilon || savedHyperparameters[4] != weightDecay) {
        throw std::runtime_error("optimizer state was saved with different hyperparameters");
    }

    stepsMade = savedSteps;
    learningRate = savedHyperparameters[0];

    for (dataAndGrads& param : paramsAndGrads) {
        file.read(reinterpret_cast<char*>(&param.gradRunAvg), sizeof(dtype));
        file.read(reinterpret_cast<char*>(&param.gradSqRunAvg), sizeof(dtype));
    }
    if (!file) throw std::runtime_error("failed to read all of file " + filename);
}

} // namespace mygrad