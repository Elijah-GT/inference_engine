#pragma once

#include <vector>
#include <cstddef>

class Tensor {
private:
	std::vector<float> data;
	std::vector<std::size_t> shape;
	std::vector<std::size_t> strides;

	// Calculates the strides which are used to determine how many steps we must take to move by one index along each dimension
	void calculateStrides();
	
	// Takes the coordinates the user has entered anc calculates the corresponding index within the data vector
	// Allows for the Tensor to be modified as if we are inputting matrix coordinates
	std::size_t calculateIndex(const std::vector<size_t>& indices) const;


public:
	//constructor, takes in dimensions for the tensor
	Tensor(const std::vector<std::size_t>& dims);

	//Returns the number of elements in the tensor
	std::size_t size() const;

	//Returns shape of Tensor
	const std::vector<std::size_t>& getShape() const;

	//Operator overloading allows us to call Tensor[2] = 5
	float& operator[](std::size_t index);

	//Const version for overloaded operator
	const float& operator[](std::size_t index) const;

	// Return strides vector
	const std::vector<std::size_t>& getstrides() const;

	float& operator()(const std::vector<std::size_t>& indices);

	const float& operator()(const std::vector<std::size_t>& indices) const;

	Tensor operator+(const Tensor& other) const;
	Tensor operator-(const Tensor& other) const;
	Tensor operator*(const Tensor& other) const;
	Tensor operator/(const Tensor& other) const;

	Tensor matmul(const Tensor& other) const;
};