#pragma once

#include "tensor.h"

// Linear class used to represent each layer within a neural network
class Linear {
private:
	Tensor weights;
	Tensor bias;

public:
	Linear(const Tensor& weights, const Tensor& bias); 

	Tensor forward(const Tensor& input) const; // Executes a single linear layer
};
