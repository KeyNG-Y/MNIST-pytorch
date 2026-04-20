import torch 
import torch.nn as nn
from model import ConvNet, ResNetMNIST
from data_preprocessing import prepare_data
import argparse
import os

def parse_args():
    parser = argparse.ArgumentParser(description='MNIST Training with Data Augmentation and Checkpoint Resume')
    parser.add_argument('--network', type=str, default='ResNet', choices=['CNN', 'ResNet'],
                        help='Choose network architecture: CNN or ResNet (default: ResNet)')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of total epochs to run (default: 10)')
    parser.add_argument('--batch_size', type=int, default=100,
                        help='Batch size (default: 100)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate (default: 0.001)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint for resume training (default: None)')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints (default: ./checkpoints)')
    return parser.parse_args()

def save_checkpoint(state, save_dir, network, epoch):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    filename = os.path.join(save_dir, f'{network}_epoch_{epoch}.ckpt')
    torch.save(state, filename)
    print(f'Checkpoint saved to {filename}')

def load_checkpoint(resume_path, device):
    if not os.path.exists(resume_path):
        raise FileNotFoundError(f'Checkpoint file not found: {resume_path}')
    
    checkpoint = torch.load(resume_path, map_location=device)
    print(f'Checkpoint loaded from {resume_path}')
    print(f"Resuming from epoch {checkpoint['epoch'] + 1}")
    
    return checkpoint

def train():
    args = parse_args()
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # trained on RTX3080ti
    print(f'Using device: {device}')

    # Choose the network
    Network = args.network
    print(f'Using network: {Network}')

    # Hyper parameters
    num_epochs = args.epochs
    num_classes = 10
    batch_size = args.batch_size
    learning_rate = args.lr

    # Prepare data using data_preprocessing module (includes random rotation and affine transformations)
    train_loader, test_loader, train_dataset, test_dataset = prepare_data(
        data_root='./', 
        batch_size=batch_size, 
        download=True, 
        shuffle_train=True
    )

    # Choose the network
    if Network == 'CNN':
        model = ConvNet(num_classes).to(device)
    elif Network == 'ResNet':
        model = ResNetMNIST(num_classes).to(device)
    else:
        print('Choose wrong network!')
        return

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Initialize starting epoch and best accuracy
    start_epoch = 0
    best_accuracy = 0.0

    # Resume from checkpoint if specified
    if args.resume:
        checkpoint = load_checkpoint(args.resume, device)
        
        # Restore model weights
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Restore optimizer state
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Restore epoch progress
        start_epoch = checkpoint['epoch'] + 1
        
        # Restore other training states if needed
        if 'best_accuracy' in checkpoint:
            best_accuracy = checkpoint['best_accuracy']
            print(f'Best accuracy from checkpoint: {best_accuracy:.2f}%')
        
        print(f'Successfully resumed training from epoch {start_epoch}')
    else:
        print('Starting training from scratch')

    # Train the model
    total_step = len(train_loader)
    
    for epoch in range(start_epoch, num_epochs):
        model.train()
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (i+1) % 100 == 0:
                print ('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}' 
                    .format(epoch+1, num_epochs, i+1, total_step, loss.item()))
        
        # Test the model after each epoch
        model.eval()  # eval mode (batchnorm uses moving mean/variance instead of mini-batch mean/variance)
        with torch.no_grad():
            correct = 0
            total = 0
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            accuracy = 100 * correct / total
            print('Test Accuracy of the model on the 10000 test images: {:.2f} %'.format(accuracy))
            
            # Update best accuracy
            if accuracy > best_accuracy:
                best_accuracy = accuracy
        
        # Save checkpoint after each epoch
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_accuracy': best_accuracy,
            'network': Network,
            'learning_rate': learning_rate,
            'num_epochs': num_epochs,
            'batch_size': batch_size
        }
        save_checkpoint(checkpoint, args.save_dir, Network, epoch + 1)

if __name__ == '__main__':
    train()
