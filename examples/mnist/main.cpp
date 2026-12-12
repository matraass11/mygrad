#include <iostream>
#include <array>
#include <filesystem>

#include "mygrad/mygrad.hpp"

#include "src/processData.hpp"
#include "src/modelRunner.hpp"

using namespace mygrad;

// the weights and the dataset are fetched on demand and resolved from the working
// directory, so a missing file means either a skipped fetch step or a binary started
// outside build/. say which, rather than failing on a bare path
static void requireFile(const std::filesystem::path& file, const std::string& fetchTarget) {
    if (!std::filesystem::exists(file)) {
        throw std::runtime_error(file.lexically_normal().string() + " not found\n"
            "fetch it from inside build/ with: cmake --build . --target " + fetchTarget + "\n"
            "every path is resolved from the working directory, so run the program from inside build/");
    }
}

int main(int argc, char* argv[]) {

    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <train|test|show>\n";
        return 1;
    }
    
    const size_t pixelsInImage = 784;
    const size_t numberOfClasses = 10;
    const size_t neurons = 100;

    Model model (
        LinearLayer( pixelsInImage, neurons ),
        ReLU(),
        LinearLayer( neurons, neurons ),
        ReLU(),
        LinearLayer( neurons, numberOfClasses )
    );


    std::string mode = argv[1];

    const std::filesystem::path weightsPath = std::filesystem::current_path() / "../model";
    const std::filesystem::path datasetDirectory = std::filesystem::current_path() / "../dataset";

    try {
        if (mode == "train") {
            requireFile(datasetDirectory / "train-images-ubyte", "fetch-mnist-dataset");
            requireFile(datasetDirectory / "train-labels-ubyte", "fetch-mnist-dataset");
            trainModel(model);
            model.save(weightsPath.string());
        } else if (mode == "test" or mode == "show") {
            requireFile(weightsPath, "fetch-mnist-model");
            requireFile(datasetDirectory / "test-images-ubyte", "fetch-mnist-dataset");
            requireFile(datasetDirectory / "test-labels-ubyte", "fetch-mnist-dataset");
            model.load(weightsPath.string());
            if (mode == "test") testModel(model);
            else showModel(model);
        } else {
            std::cerr << "Invalid mode: " << mode << "\n";
            std::cerr << "Expected one of: train, test, show\n";
            return 1;
        }
    } catch (const std::exception& e) {
        // print and fail: returning 0 here would turn a real failure green in CI
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

}
