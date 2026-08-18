#include <catch2/catch_test_macros.hpp>

#include <stdexcept>
#include <vector>

#include "mygrad/mygrad.hpp"

using namespace mygrad;

// Regression cover for the memory-safety and correctness defects in Tensor.
// Every case here failed, or was undefined, before the fix.

TEST_CASE("a too long vector is rejected before it is copied", "[tensor]") {
    // the copy used to run first, writing four elements into a buffer of three
    // and only then throwing — a heap overflow the sanitizer job catches
    REQUIRE_THROWS_AS(Tensor(std::vector<dtype>{1, 2, 3, 4}, {1, 3}), std::runtime_error);
    REQUIRE_THROWS_AS(Tensor(std::vector<dtype>{1, 2}, {1, 3}), std::runtime_error);

    REQUIRE_NOTHROW(Tensor(std::vector<dtype>{1, 2, 3}, {1, 3}));
}


#ifndef NDEBUG // the bounds checks only exist in debug builds
TEST_CASE("the bounds check rejects the element one past the end", "[tensor]") {
    Tensor tensor = Tensor::zeros({2, 3});

    REQUIRE_NOTHROW(tensor.at({1, 2}));       // the last element
    REQUIRE_THROWS_AS(tensor.at({1, 3}), std::runtime_error);    // loc == length, admitted by the old >
    REQUIRE_THROWS_AS(tensor.gradAt({1, 3}), std::runtime_error);
}


TEST_CASE("a linear layer forwards under the tightened bounds check", "[tensor]") {
    // LinearLayer built its transform_reduce end pointer through at(), one column
    // past the row, and only the off-by-one check let it pass
    LinearLayer layer(3, 2, {1, 0, 0,
                             0, 1, 0});
    Tensor input({1, 2, 3,
                  4, 5, 6}, {2, 3});

    REQUIRE_NOTHROW(layer.forward(input));
    REQUIRE(layer.outputTensor.at({0, 0}) == 1);
    REQUIRE(layer.outputTensor.at({0, 1}) == 2);
    REQUIRE(layer.outputTensor.at({1, 0}) == 4);
    REQUIRE(layer.outputTensor.at({1, 1}) == 5);
}
#endif


TEST_CASE("equality compares shape and contents, not pointers", "[tensor]") {
    Tensor tensor({1, 2, 3}, {1, 3});
    Tensor sameNumbers({1, 2, 3}, {1, 3});
    Tensor otherNumbers({1, 2, 4}, {1, 3});
    Tensor sameNumbersOtherShape({1, 2, 3}, {3, 1});

    REQUIRE(tensor == sameNumbers); // the defaulted operator compared the two unique_ptrs
    REQUIRE_FALSE(tensor == otherNumbers);
    REQUIRE_FALSE(tensor == sameNumbersOtherShape);

    sameNumbers.grads[0] = 7; // grads are training state, not identity
    REQUIRE(tensor == sameNumbers);
}


TEST_CASE("the standard deviation of a single element is refused", "[tensor]") {
    Tensor single({5}, {1});

    REQUIRE_THROWS_AS(single.std(), std::runtime_error); // used to divide by length - 1 == 0
    REQUIRE(single.mean() == 5);
}


TEST_CASE("standartize refuses a tensor it would turn into NaNs", "[tensor]") {
    Tensor constant({2, 2, 2, 2}, {2, 2});

    REQUIRE_THROWS_AS(standartize(constant), std::runtime_error);
}


TEST_CASE("max and argmax hold values below the old INT_MIN sentinel", "[tensor]") {
    // powers of two, so the literals are exact in a single-precision build too
    Tensor tensor({-4294967296.0, -8589934592.0,
                            -9.0,          -1.0}, {2, 2});

    Tensor maxima = tensor.max(1);
    REQUIRE(maxima.dimensions == TensorDims{2, 1});
    REQUIRE(maxima.at({0, 0}) == -4294967296.0); // INT_MIN is -2.147e9: the sentinel used to win this row
    REQUIRE(maxima.at({1, 0}) == -1.0);

    Tensor indices = tensor.argmax(1);
    REQUIRE(indices.dimensions == TensorDims{2, 1});
    REQUIRE(indices.at({0, 0}) == 0); // argmax read its sentinel back as a size_t index
    REQUIRE(indices.at({1, 0}) == 1);
}
