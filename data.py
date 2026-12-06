from torchvision import datasets, transforms

# name -> (torchvision class, transform). Add new datasets here.
DATASETS = {
    "mnist": (datasets.MNIST, transforms.ToTensor()),
    "fashion_mnist": (datasets.FashionMNIST, transforms.ToTensor()),
}


def get_dataset(name, train=True, root="data"):
    """Returns a dataset of (image, label) pairs, images in [0, 1] with shape (1, 28, 28)."""
    cls, transform = DATASETS[name]
    return cls(root, train=train, download=True, transform=transform)