import os
import struct
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

class EduAdaptCNN(nn.Module):
    """CNN ligera de 2 bloques convolucionales con MaxPooling y Dropout para MNIST (28x28)."""
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        # Bloque convolucional 1: (1, 28, 28) -> (16, 14, 14)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        # Bloque convolucional 2: (16, 14, 14) -> (32, 7, 7)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(0.25)

        # Clasificador completamente conectado
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.dropout2 = nn.Dropout(0.25)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        return self.fc2(x)


def cargar_idx_imagenes(ruta: str) -> np.ndarray:
    """Lee un archivo MNIST idx3-ubyte local y devuelve un arreglo (N, 28, 28) uint8."""
    with open(ruta, "rb") as f:
        _, num_imgs, filas, cols = struct.unpack(">IIII", f.read(16))
        datos = np.frombuffer(f.read(), dtype=np.uint8)
    return datos.reshape(num_imgs, filas, cols)


def cargar_idx_etiquetas(ruta: str) -> np.ndarray:
    """Lee un archivo MNIST idx1-ubyte local y devuelve un arreglo (N,) uint8."""
    with open(ruta, "rb") as f:
        _, _ = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)


class MNISTLocalDataset(Dataset):
    """Dataset ligero para cargar arreglos de MNIST en memoria sin descargas externas."""

    def __init__(self, imagenes: np.ndarray, etiquetas: np.ndarray, transform=None):
        self.imagenes = imagenes
        self.etiquetas = etiquetas
        self.transform = transform

    def __len__(self) -> int:
        return len(self.etiquetas)

    def __getitem__(self, idx: int):
        img = Image.fromarray(self.imagenes[idx], mode="L")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.etiquetas[idx])


def preprocesar_imagen_propia(fuente) -> torch.Tensor:
    """
    Prepara una foto o dibujo propio (ruta o PIL.Image) al formato MNIST (1, 1, 28, 28).
    Invierte colores automáticamente si el fondo es claro (papel blanco con tinta oscura).
    """
    img = Image.open(fuente) if isinstance(fuente, (str, os.PathLike)) else fuente
    img = img.convert("L")

    # Si el brillo promedio es alto, asumimos fondo blanco y lo invertimos al estilo MNIST
    if np.array(img).mean() > 127:
        img = ImageOps.invert(img)

    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])
    return transform(img).unsqueeze(0)