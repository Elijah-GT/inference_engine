#pragma once

#include <vector>
#include <cstddef>

class Tensor {
private:
	std::vector<float> data;
	std::vector<std::size_t> shape;
	std::vector<std::size_t> strides;

	void calculateStrides();

public:
	//constructor, takes in dimensions for the tensor
	Tensor(const std::vector<std::size_t>& dims);

	//Returns the number of elements in the tensor
	std::size_t size() const;

	//Returns shape of Tensor
	const std::vector<std::size_t>& getShape() const;

	//Operator overloading allows us to call Tensor[2] = 5
	float& operator[](std::size_t index);

	//Const verstion for overloaded operator
	const float& operator[](std::size_t index) const;

	// Return strides vector
	const std::vector<std::size_t>& getstrides() const;

	std::size_t& operator()(std::size_t row, std::size_t column);


};