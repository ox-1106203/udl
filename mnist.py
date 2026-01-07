"""
Standard MNIST dataset loading using PyTorch's torchvision.
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from acquisition import BalancedRandomSubset

# Transform: convert to tensor and normalize
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Training dataset
mnist_train = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

# Test dataset
mnist_test = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

small_mnist_train = BalancedRandomSubset(mnist_train, size=1000, num_classes=10)
small_mnist_test = BalancedRandomSubset(mnist_test, size=1000, num_classes=10)