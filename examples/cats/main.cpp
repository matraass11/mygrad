#include <iostream>
#include <vector> 
#include <utility>

#include <filesystem>

#include "mygrad/mygrad.hpp"

#include "src/processData.hpp"
#include "src/modelRunner.hpp"
#include "src/cli.hpp"

using namespace mygrad;

#define DEFAULT_AMOUNT_OF_IMAGES 10

// weights and data are resolved from the working directory, so a missing file means
// a skipped download or a binary started outside build/. say which, and how to get it,
// rather than failing on a bare path
static void requireFile(const std::filesystem::path& file, const std::string& howToGetIt) {
    if (!std::filesystem::exists(file)) {
        throw std::runtime_error(std::filesystem::absolute(file).lexically_normal().string() + " not found\n"
            + howToGetIt + "\n"
            "every path is resolved from the working directory, so run the program from inside build/");
    }
}

static const std::string catsDatasetDownload =
    "the cat dataset is a manual download from kaggle: see examples/cats/README.md";

int main(int argc, char* argv[]) {
    

    CLIOptions options;
    try {
        options = parseArguments(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

    const size_t latent = 128;
    
    const size_t imageSizeBeforeLatent = 256*4*4;

    Model encoder {
        Conv2d(3, 32, 3, 2, 1), // B x 32 x 32 x 32
        ReLU(),
        Conv2d(32, 64, 3, 2, 1), // B x 64 x 16 x 16
        ReLU(),
        Conv2d(64, 128, 3, 2, 1), // B x 128 x 8 x 8
        ReLU(),
        Conv2d(128, 256, 3, 2, 1), // B x 256 x 4 x 4
        ReLU(),
        Reshape({1, imageSizeBeforeLatent}, 0),
        LinearLayer(imageSizeBeforeLatent, latent * 2)
    };

    Model decoder {
        LinearLayer(latent, imageSizeBeforeLatent),
        Reshape({1, 256, 4, 4}, 0),
        Upsample(2), Conv2d(256, 128, 3, 1, 1), ReLU(),
        Upsample(2), Conv2d(128, 64, 3, 1, 1), ReLU(),
        Upsample(2), Conv2d(64, 32, 3, 1, 1), ReLU(),
        Upsample(2), Conv2d(32, 3, 3, 1, 1),
        Sigmoid()
    };


    try {
        if (options.mode == "train") {

            requireFile("../catsData/Data", catsDatasetDownload);
            Dataset images = loadCatImages(0.9, 0.1);

            trainModel(encoder, decoder, images);
            encoder.save("../newly_trained_encoder.model");
            decoder.save("../newly_trained_decoder.model");

        } else if (options.mode == "reconstruct") {

            requireFile("../pretrained_encoder.model", "fetch it from inside build/ with: cmake --build . --target fetch-cats-encoder");
            requireFile("../pretrained_decoder.model", "fetch it from inside build/ with: cmake --build . --target fetch-cats-decoder");
            requireFile("../catsData/Data", catsDatasetDownload);
            Dataset images = loadCatImages(0.9, 0.1);

            encoder.load("../pretrained_encoder.model");
            decoder.load("../pretrained_decoder.model");
            reconstructImages(encoder, decoder, images.eval, "../testImages");
            std::cout << "original and reconstructed images have been saved to 'cats/testImages/'\n";

        } else if (options.mode == "generate") {

            size_t amountOfImages = options.amountOfImages.value_or(DEFAULT_AMOUNT_OF_IMAGES);

            requireFile("../pretrained_decoder.model", "fetch it from inside build/ with: cmake --build . --target fetch-cats-decoder");
            decoder.load("../pretrained_decoder.model");
            generateImages(decoder, latent, "../newCats", amountOfImages);
            std::cout << "new images have been saved to 'cats/newCats/'\n";
        }
    } catch (const std::exception& e) {
        // print and fail: returning 0 here would turn a real failure green in CI
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

}