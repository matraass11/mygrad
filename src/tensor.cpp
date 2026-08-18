#include <memory>
#include <iostream>
#include <format>
#include <cmath>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include "mygrad/tensor.hpp"

#include "mygrad/helper.hpp"

namespace mygrad {

Tensor::Tensor( const TensorDims& dimensions )
try:
    length(lengthFromDimensions(dimensions)),
    dimensions(dimensions),
    strides(stridesFromDimensions(dimensions)),
    data(std::make_unique<dtype[]>(length)),
    grads(std::make_unique<dtype[]>(length)) {}

catch (const std::bad_alloc& e) {
    std::cerr << "check if the dimensions provided for tensor are not too big. dimensions: \n" << dimensions;
    throw;
}


Tensor::Tensor( const std::vector<dtype>& dataVector,
                const TensorDims& dimensions ) : 
                
    Tensor(dimensions) 

    {
        if (dataVector.size() != length) { // before the copy: a longer vector would write past data
            std::cerr << dataVector.size() << " != " << length << "\n";
            throw std::runtime_error("tensor initialized with vector of wrong size"); 
        }

        std::copy(dataVector.begin(), dataVector.end(), data.get());
    }

Tensor Tensor::zeros( const TensorDims& dimensions ) {
    return Tensor(dimensions);
}


void Tensor::print() const {
    if (dimensions.size() > 1) {
        printRecursively(0, 0, true, false);
    }
    else {
        printRecursively(0, 0, false, false);
    }
    std::cout << "\n\n";
}

void Tensor::printGrad() const {
    if (dimensions.size() > 1) {
        printRecursively(0, 0, true, true);
    }
    else {
        printRecursively(0, 0, false, true);
    }
    std::cout << "\n\n";
}

dtype& Tensor::at(const TensorIndices& indices) {
    #ifndef NDEBUG
        if (indices.size() != dimensions.size()){
            throw std::runtime_error("invalid size of indices to convert to location in 1d");
        } 
    #endif

    const size_t loc = indicesToLocationIn1dArray(indices);

    #ifndef NDEBUG
    if (loc >= length){
        throw std::runtime_error("indices to be converted to location in 1d are out of bound");
    }
    #endif

    return data[loc];
}

dtype Tensor::at(const TensorIndices& indices) const {
    #ifndef NDEBUG
        if (indices.size() != dimensions.size()){
            throw std::runtime_error("invalid size of indices to convert to location in 1d");
        } 
    #endif

    const size_t loc = indicesToLocationIn1dArray(indices);

    #ifndef NDEBUG
    if (loc >= length){
        throw std::runtime_error("indices to be converted to location in 1d are out of bound");
    }
    #endif

    return data[loc];
}

dtype& Tensor::gradAt(const TensorIndices& indices) {
    #ifndef NDEBUG
        if (indices.size() != dimensions.size()){
            throw std::runtime_error("invalid size of indices to convert to location in 1d");
        } 
    #endif

    const size_t loc = indicesToLocationIn1dArray(indices);

    #ifndef NDEBUG
    if (loc >= length){
        throw std::runtime_error("indices to be converted to location in 1d are out of bound");
    }
    #endif

    return grads[loc];
}

dtype Tensor::gradAt(const TensorIndices& indices) const {
    #ifndef NDEBUG
        if (indices.size() != dimensions.size()){
            throw std::runtime_error("invalid size of indices to convert to location in 1d");
        } 
    #endif

    const size_t loc = indicesToLocationIn1dArray(indices);

    #ifndef NDEBUG
    if (loc >= length){
        throw std::runtime_error("indices to be converted to location in 1d are out of bound");
    }
    #endif

    return grads[loc];
}

bool Tensor::operator==(const Tensor& other) const {
    if (dimensions != other.dimensions) {
        return false;
    }
    return std::equal(data.get(), data.get() + length, other.data.get());
}

size_t Tensor::lengthFromDimensions(const TensorDims& dimensions) {
    size_t length = 1;
    for (size_t i=0; i<dimensions.size(); i++){
        length *= dimensions[i];
    }
    return length;
}

TensorStrides Tensor::stridesFromDimensions(const TensorDims& dimensions) {
    TensorStrides strides(dimensions.size());
    int currentStride = 1;
    for (int i = strides.size()-1; i >= 0; i--) {
        strides[i] = currentStride;
        currentStride *= dimensions[i];
    }
    return strides;
}

size_t Tensor::indicesToLocationIn1dArray(const TensorDims& indices) const noexcept {
    size_t locationOfElementInDataArray = 0;
    size_t dimensionality = dimensions.size();
    for (size_t i=0; i < dimensionality; i++){
        locationOfElementInDataArray += indices[i] * strides[i];
    }

    return locationOfElementInDataArray;
}

TensorDims Tensor::locationIn1dArrayToIndices(size_t location) const {
    if (location >= length) {
        std::cerr << location << " - location\n";
        throw std::runtime_error("location to be converted to indices is out of range");
    }

    TensorDims indices(dimensions.size());
    for (size_t i = 0; i < indices.size() ; i++) {
        indices[i] = location / strides[i];
        location -= indices[i] * strides[i];
    }
    return indices;
}

void Tensor::printRecursively(size_t start, size_t dimension, bool printByBlocks, bool printGrad) const {
    int increment = strides[dimension];
    size_t thisDimShape = dimensions[dimension];
    std::cout << "[";
    if ( printByBlocks ) {
        std::cout << "  ";
    }
    for (size_t i=0; i < thisDimShape; i++) {
        if (dimension == dimensions.size() - 1){
            if (printGrad) {
                std::cout << std::format("{:#.4F}", grads[start+i]);
            }
            else {
                std::cout << std::format("{:#.4F}", data[start+i]);
            }
        }
        else {
            if (dimensions.size() - dimension == 2) {
                printByBlocks = false;
            }
            printRecursively(start + i*increment, dimension+1, printByBlocks, printGrad);
        }
        if (i < thisDimShape-1) {
            std::cout << ", ";
            if (printByBlocks) {
                std::cout << "\n   ";
            }
        }
    }
    if (printByBlocks) {
        std::cout << "  ";
    }
    std::cout << "]";
}

Tensor Tensor::operator+( const Tensor& other ) const {
    if (dimensions != other.dimensions) {
        throw std::runtime_error("dimensions must match for unary operations");
    }
    Tensor output(zeros(dimensions));
    for (size_t i = 0; i < length; i++) {
        output.data[i] = data[i] + other.data[i];
    }
    return output;
}

Tensor Tensor::operator-( const Tensor& other ) const {
    if (dimensions != other.dimensions) {
        throw std::runtime_error("dimensions must match for unary operations");
    }
    Tensor output(zeros(dimensions));
    for (size_t i = 0; i < length; i++) {
        output.data[i] = data[i] - other.data[i];
    }
    return output;
}

Tensor Tensor::substractColumn( const Tensor& column ) const {

    if (dimensions.size() != 2 or column.dimensions.size() != 2 
        or column.dimensions[0] != dimensions[0] or column.dimensions[1] != 1) {
            throw std::runtime_error("wrond dims for substractColumn");
    }

    Tensor output(zeros(dimensions));
    for (size_t i = 0; i < length; i++) {
        output.data[i] = data[i] - column.data[i/dimensions[1]];
    }
    return output;
}

Tensor Tensor::addColumn( const Tensor& column ) const {

    if (dimensions.size() != 2 or column.dimensions.size() != 2 
        or column.dimensions[0] != dimensions[0] or column.dimensions[1] != 1) {
            throw std::runtime_error("wrond dims for substractColumn");
    }

    Tensor output(zeros(dimensions));
    for (size_t i = 0; i < length; i++) {
        output.data[i] = data[i] + column.data[i/dimensions[1]];
    }
    return output;
}

void Tensor::checkValidityOfDimension( int dimension ) const {
    if ( dimension < 0 or dimension >= static_cast<int>(dimensions.size())) {
        throw std::runtime_error("dimension out of range, exiting");
    }
}


Tensor Tensor::exp() const {
    Tensor expedTensor( zeros(dimensions) );
    for (size_t i = 0; i < length; i++) {
        expedTensor.data[i] = std::exp(data[i]);
    }
    return expedTensor;
}

Tensor Tensor::log() const {
    Tensor loggedTensor( zeros(dimensions) );
    for (size_t i = 0; i < length; i++) {
        loggedTensor.data[i] = std::log(data[i]);
    }
    return loggedTensor;
}

Tensor Tensor::max(int dim) const {
    if ( dim < 0 ) {
        dim = dimensions.size() + dim;
    }
    checkValidityOfDimension( dim );

    TensorDims dimsOfMaxTensor = dimensions;
    dimsOfMaxTensor[dim] = 1;
    Tensor maxTensor( std::vector<dtype>(lengthFromDimensions(dimsOfMaxTensor), std::numeric_limits<dtype>::lowest()), dimsOfMaxTensor );

    size_t offsetBetweenElementsOfThisDim = strides[dim];
    size_t totalSizeOfThisDim = dimensions[dim] * offsetBetweenElementsOfThisDim;
    size_t locInMax;
    for (size_t i = 0; i < length; i++) {
        locInMax = i % offsetBetweenElementsOfThisDim + (i / totalSizeOfThisDim) * offsetBetweenElementsOfThisDim;
        if (this->data[i] > maxTensor.data[locInMax]) {
            maxTensor.data[locInMax] = this->data[i];
        }
    }

    return maxTensor;
}   

Tensor Tensor::sum(int dim) const {
    if ( dim < 0 ) {
        dim = dimensions.size() + dim;
    }
    checkValidityOfDimension( dim );

    TensorDims dimsOfSumTensor = dimensions;
    dimsOfSumTensor[dim] = 1;
    Tensor sumTensor( zeros(dimsOfSumTensor) );

    size_t offsetBetweenElementsOfThisDim = strides[dim];
    size_t totalSizeOfThisDim = dimensions[dim] * offsetBetweenElementsOfThisDim;
    size_t locInSum;
    for (size_t i = 0; i < length; i++) {
        locInSum = i % offsetBetweenElementsOfThisDim + (i / totalSizeOfThisDim) * offsetBetweenElementsOfThisDim;
        sumTensor.data[locInSum] += this->data[i];
    }

    return sumTensor;
}

Tensor Tensor::argmax(int dim) const {
    if ( dim < 0 ) {
        dim = dimensions.size() + dim;
    }
    checkValidityOfDimension( dim );

    TensorDims dimsOfArgmaxTensor = dimensions;
    dimsOfArgmaxTensor[dim] = 1;
    Tensor argmaxTensor( zeros(dimsOfArgmaxTensor) );

    // the running maxima are kept beside the indices rather than read back out of
    // them: the old code stored the sentinel in argmaxTensor and then converted it
    // to a size_t index, which is undefined for a negative dtype.
    std::vector<dtype> runningMaxima( argmaxTensor.length, std::numeric_limits<dtype>::lowest() );

    size_t offsetBetweenElementsOfThisDim = strides[dim];
    size_t totalSizeOfThisDim = dimensions[dim] * offsetBetweenElementsOfThisDim;
    size_t locInArgmax;
    for (size_t i = 0; i < length; i++) {
        locInArgmax = i % offsetBetweenElementsOfThisDim + (i / totalSizeOfThisDim) * offsetBetweenElementsOfThisDim;
        if (this->data[i] > runningMaxima[locInArgmax]) {
            runningMaxima[locInArgmax] = this->data[i];
            argmaxTensor.data[locInArgmax] = locationIn1dArrayToIndices(i)[dim];
        }
    }

    return argmaxTensor;
}

dtype Tensor::mean() const {
    dtype sum = 0;
    for (size_t i = 0; i < length; i++) {
        sum += data[i];
    }
    return sum / length;
}

dtype Tensor::std() const {
    if (length < 2) { // sample standard deviation divides by length - 1
        throw std::runtime_error("standard deviation of a tensor with fewer than two elements");
    }

    dtype sumOfSquareDifferences = 0;
    dtype mean = this->mean();
    for (size_t i = 0; i < length; i++) {
        sumOfSquareDifferences += (data[i] - mean)*(data[i] - mean);
    }

    return std::sqrt(sumOfSquareDifferences/(length-1));
}

} // namespace mygrad