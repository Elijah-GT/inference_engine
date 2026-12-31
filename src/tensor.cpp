#include "Tensor.h"
#include <stdexcept>

Tensor::Tensor(const std::vector<std::size_t>& dims) {
	// Store dimensions
	shape = dims;
	
	// Calculate number of elements
	std::size_t numElements{1};
	for (std::size_t i = 0; i < dims.size(); ++i) {
		numElements *= dims[i];
	}

	// Allocate and initialize elements
	data.resize(numElements);

	calculateStrides();
}

void Tensor::calculateStrides() {
	strides.resize(shape.size());

	if (shape.empty()) {
		return;
	}

	strides.back() = 1;

	for (std::size_t i = shape.size() - 1; i > 0; --i) {
		strides[i - 1] = strides[i] * shape[i];
	}
}

std::size_t Tensor::calculateIndex(const std::vector<std::size_t>& indices) const {
	if (indices.size() != shape.size()) {
		throw std::invalid_argument(
			"Incorrect number of indices"
		);
	}

	std::size_t index{ 0 };

	for (std::size_t i = 0; i < indices.size(); ++i) {
		if (indices[i] >= shape[i]) {
			throw std::out_of_range(
				"Tensor index out of bounds"
			);
		}

		index += indices[i] * strides[i];
	}

	return index;
}

std::size_t Tensor::size() const {
	return data.size();
}

const std::vector<std::size_t>& Tensor::getShape() const {
	return shape;
}

float& Tensor::operator[](std::size_t index) {
	return data[index];
}

const float& Tensor::operator[](std::size_t index) const {
	return data[index];
}

float& Tensor::operator()(const std::vector<std::size_t>& indices) {
	return data[calculateIndex(indices)];
}

const float& Tensor::operator()(const std::vector<std::size_t>& indices) const{
	return data[calculateIndex(indices)];
}

Tensor Tensor::operator+(const Tensor& other) const{
	if (shape != other.shape) {
		throw std::invalid_argument(
			"Tensor shapes must match"
		);
	}

	// Result must be same shape as original tensors so we define its dimensions based on their shape
	Tensor result(shape); 
	
	for (std::size_t i = 0; i < data.size(); ++i) {
		result.data[i] = data[i] + other.data[i];
	}

	return result;
}

Tensor Tensor::operator-(const Tensor& other) const {
	if (shape != other.shape) {
		throw std::invalid_argument(
			"Tensor shapes must match"
		);
	}

	// Result must be same shape as original tensors so we define its dimensions based on their shape
	Tensor result(shape);

	for (std::size_t i = 0; i < data.size(); ++i) {
		result.data[i] = data[i] - other.data[i];
	}

	return result;
}

Tensor Tensor::operator*(const Tensor& other) const {
	if (shape != other.shape) {
		throw std::invalid_argument(
			"Tensor shapes must match"
		);
	}

	// Result must be same shape as original tensors so we define its dimensions based on their shape
	Tensor result(shape);

	for (std::size_t i = 0; i < data.size(); ++i) {
		result.data[i] = data[i] * other.data[i];
	}

	return result;
}

Tensor Tensor::operator/(const Tensor& other) const {
	if (shape != other.shape) {
		throw std::invalid_argument(
			"Tensor shapes must match"
		);
	}

	// Result must be same shape as original tensors so we define its dimensions based on their shape
	Tensor result(shape);

	for (std::size_t i = 0; i < data.size(); ++i) {
		if (other.data[i] == 0.0) {
			throw std::domain_error("Division by zero");
		}
		result.data[i] = data[i] / other.data[i];
	}

	return result;
}