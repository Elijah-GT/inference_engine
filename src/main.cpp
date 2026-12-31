#include <iostream>
#include "tensor.h"
#include "activations.h"

void printTensor(const Tensor& t) {
	for (std::size_t i = 0; i < t.size(); ++i) {
		std::cout << t[i] << " ";
	}

	std::cout << "\n";
}

int main() {
	Tensor a({ 5 });

	a[0] = -3.0f;
	a[1] = -1.0f;
	a[2] = 0.0f;
	a[3] = 1.0f;
	a[4] = 3.0f;

	printTensor(relu(a));
	printTensor(sigmoid(a));
	printTensor(tanh(a));
}