#include "sequential.h"

Sequential::Sequential() : stages() {
}

void Sequential::add(const Linear& layer, Activation activation) {
	stages.push_back({ layer, activation });
}

Tensor Sequential::forward(const Tensor& input) const {
	Tensor output = input;

	for (std::size_t i = 0; i < stages.size(); ++i) {
		output = stages[i].layer.forward(output);

		switch (stages[i].activation) {
		case Activation::ReLU:
			output = relu(output);
			break;

		case Activation::Sigmoid:
			output = sigmoid(output);
			break;

		case Activation::Tanh:
			output = tanh(output);
			break;

		case Activation::Softmax:
			output = softmax(output);
			break;

		default:
			break;
		}

	}

	return output;
}