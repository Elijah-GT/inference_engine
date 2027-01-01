#pragma once

#include "linear.h"
#include "activations.h"
#include <vector>

enum class Activation {
	None,
	ReLU,
	Sigmoid,
	Tanh,
	Softmax
};

class Sequential {
private:
	struct Stage {
		Linear layer;
		Activation activation;
	};

	std::vector<Stage> stages;

public:
	Sequential();

	void add(const Linear& layer, Activation activation = Activation::None);

	Tensor forward(const Tensor& input) const;
};