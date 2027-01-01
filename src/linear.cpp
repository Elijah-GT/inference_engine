#include "linear.h"

Linear::Linear(const Tensor& weights, const Tensor& bias) : weights(weights), bias(bias)  {
}

// Executes a single linear layer
Tensor Linear::forward(const Tensor& input) const {
	return weights.matmul(input) + bias;
}