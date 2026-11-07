import torch
import torchvision
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  
])

mnist_train = torchvision.datasets.MNIST(
    root='./data',       
    train=True,         
    download=True,      
    transform=transform
)

data_loader = torch.utils.data.DataLoader(
    mnist_train,
    batch_size=4,
    shuffle=True,
    num_workers=2      
)