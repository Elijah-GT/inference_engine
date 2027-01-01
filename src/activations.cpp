#include "activations.h"
#include <algorithm>
#include <cmath>

// Performs relu activation function on an input layer
Tensor relu(const Tensor& input) {
	Tensor result(input.getShape());

	for (std::size_t i = 0; i < input.size(); ++i) {
		result[i] = std::max(0.0f, input[i]);
	}

	return result;
}

// Performs sigmoid activation function on an input layer
Tensor sigmoid(const Tensor& input) {
	Tensor result(input.getShape());

	for (std::size_t i = 0; i < input.size(); ++i) {
		result[i] = 1.0f / (1.0f + std::exp(-input[i]));
	}

	return result;
}

// Performs tanh activation function on an input layer
Tensor tanh(const Tensor& input) {
	Tensor result(input.getShape());

	for (std::size_t i = 0; i < input.size(); ++i) {
		result[i] = std::tanh(input[i]);
	}

	return result;
}

// Performs softmax activation function on an input layer
Tensor softmax(const Tensor& input) {
	Tensor result(input.getShape());

	float maxVal = input[0];
	for (std::size_t i = 0; i < input.size(); ++i) {
		maxVal = std::max(maxVal, input[i]);
	}

	float sum{0.0};
	for (std::size_t i = 0; i < input.size(); ++i) {
		result[i] = std::exp(input[i] - maxVal);
		sum += result[i];
	}

	for (std::size_t i = 0; i < input.size(); ++i) {
		result[i] /= sum;
	}

	return result;
}