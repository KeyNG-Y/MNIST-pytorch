import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torch

def get_train_transform():
    """
    Get training data transform with data augmentation strategies.
    Includes random rotation and affine transformations.
    """
    train_transform = transforms.Compose([
        transforms.RandomRotation(degrees=15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor()
    ])
    return train_transform

def get_test_transform():
    """
    Get test data transform (no augmentation).
    """
    test_transform = transforms.Compose([
        transforms.ToTensor()
    ])
    return test_transform

def get_datasets(data_root='./', download=True):
    """
    Get train and test datasets with appropriate transforms.
    
    Args:
        data_root: Root directory for data storage
        download: Whether to download data if not present
    
    Returns:
        train_dataset, test_dataset
    """
    train_transform = get_train_transform()
    test_transform = get_test_transform()
    
    train_dataset = datasets.MNIST(root=data_root, train=True, download=download, transform=train_transform)
    test_dataset = datasets.MNIST(root=data_root, train=False, download=download, transform=test_transform)
    
    return train_dataset, test_dataset

def get_data_loaders(train_dataset, test_dataset, batch_size=100, shuffle_train=True):
    """
    Get train and test data loaders.
    
    Args:
        train_dataset: Training dataset
        test_dataset: Test dataset
        batch_size: Batch size for data loaders
        shuffle_train: Whether to shuffle training data
    
    Returns:
        train_loader, test_loader
    """
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=shuffle_train)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

def prepare_data(data_root='./', batch_size=100, download=True, shuffle_train=True):
    """
    High-level function to prepare all data components.
    
    Args:
        data_root: Root directory for data storage
        batch_size: Batch size for data loaders
        download: Whether to download data if not present
        shuffle_train: Whether to shuffle training data
    
    Returns:
        train_loader, test_loader, train_dataset, test_dataset
    """
    train_dataset, test_dataset = get_datasets(data_root, download)
    train_loader, test_loader = get_data_loaders(train_dataset, test_dataset, batch_size, shuffle_train)
    
    return train_loader, test_loader, train_dataset, test_dataset
