#include <iostream>
#include "tensor.h"

void printTensor(const Tensor& t) {
	for (std::size_t i = 0; i < t.size(); ++i) {
		std::cout << t[i] << " ";
	}

	std::cout << "\n";
}

int main() {
	Tensor a({ 2, 3 });
	Tensor b({ 2, 3 });

	for (std::size_t i = 0; i < a.size(); ++i) {
		a[i] = static_cast<float>(i + 1) * 2;
		b[i] = static_cast<float>(i + 1);
	}

	printTensor(a + b);
	printTensor(a - b);
	printTensor(a * b);
	printTensor(a / b);
}