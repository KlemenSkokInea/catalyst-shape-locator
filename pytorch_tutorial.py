
import torch


# https://www.youtube.com/watch?v=r1bquDz5GGA



# 1. nacini za init tensorja

# 1.1 - from existing data
data = [[1, 2, 3], [4, 5, 6]]
my_tensor = torch.tensor(data)

print(my_tensor)

# 1.2 - from a desired shape (you know the shape and not the values)
shape = (2, 3) # (rows, columns)

t_ones = torch.ones(shape)
t_zeros = torch.zeros(shape)
t_random = torch.randn(shape)

print(t_random)

# 1.3 - mimick another tensor (you already have a tensor, and you want another one with the exact shape and datatype (datatype can be overriden))
my_new_tensor = torch.randn_like(my_tensor, dtype=torch.float)

print(my_new_tensor)


# 2. - atributi tensorja

# 2.1. tensor.shape
    # -> tuple (rows, columns)

# 2.2 .device
    # -> kje je

# 2.3 .dtype
    # -> default je float32


# 3. AUTOGRAD
my_tensor = torch.tensor(shape, requires_grad=True)
# -> my_tensor.requires_grad == True
# -> my_tensor.grad_fn() -> vrne operacijo, ki je naredila tensor (uporablja se za backprop)


# 4. Tensor multiplication

# 4.1 element-wise multiplication (*)
a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[10, 20], [30, 40]])

# requires exact same shape of the tensors
element_wise_product = a * b
"""
torch.tensor([[10, 40],
              [90, 160]])
"""

# 4.1 Matrix multiplication (@)
m1 = [[1, 2, 3], [4, 5, 6]]         # size a x b
m2 = [[7, 8], [9, 10], [11, 12]]    # size c x d

# pogoj: b == c (m1 cols == m2 rows)
# result: size b x c
matrix_product = m1 @ m2
"""
torch.tensor([[ 58,  64],
                [139, 154]])
"""
