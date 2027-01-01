#include <iostream>
#include "tensor.h"
#include "activations.h"
#include "sequential.h"

void printTensor(const Tensor& t) {
	for (std::size_t i = 0; i < t.size(); ++i) {
		std::cout << t[i] << " ";
	}

	std::cout << "\n";
}

int main() {
	// Input
	Tensor input({ 2, 1 });
	input[0] = 1.0f;
	input[1] = 3.0f;

	// First layer weights
	Tensor w1({ 3, 2 });
	w1[0] = 1.0f;
	w1[1] = -1.0f;
	w1[2] = 2.0f;
	w1[3] = 1.0f;
	w1[4] = -1.0f;
	w1[5] = 2.0f;

	// First layer biases
	Tensor b1({ 3, 1 });
	b1[0] = 0.0f;
	b1[1] = 0.0f;
	b1[2] = -1.0f;

	// Second layer weights
	Tensor w2({ 2, 3 });
	w2[0] = 1.0f;
	w2[1] = 2.0f;
	w2[2] = -1.0f;
	w2[3] = -1.0f;
	w2[4] = 1.0f;
	w2[5] = 1.0f;

	// Second layer biases
	Tensor b2({ 2, 1 });
	b2[0] = 1.0f;
	b2[1] = -1.0f;

	// Initialize layers
	Linear layer1(w1, b1);
	Linear layer2(w2, b2);

	// Create stages
	Sequential model;

	model.add(layer1, Activation::ReLU);
	model.add(layer2, Activation::Softmax);

	// Execute network
	Tensor output = model.forward(input);
	for (std::size_t i = 0; i < output.size(); ++i) {
		std::cout << output[i] << " ";
	}

	return 0;
}