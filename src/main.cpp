#include <iostream>
#include "tensor.h"

int main() {
	Tensor a({ 2, 3 });

	for (std::size_t i = 0; i < a.size(); ++i) {
		a[i] = i + 1;
	}

	std::cout << "Size: " << a.size() << "\n";

	std::cout << "Shape: ";
	for (std::size_t dim : a.getShape()) {
		std::cout << dim << " ";
	}
	std::cout << std::endl;

	std::cout << "Data";
	for (std::size_t i = 0; i < a.size(); ++i) {
		std::cout << a[i] << " ";
	}

	return 0;
}