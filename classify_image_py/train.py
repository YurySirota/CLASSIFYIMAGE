from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import models
from torchvision import transforms
from tqdm import tqdm
# import dvc


def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Обучает модель в течение одной эпохи.

    Выполняет полный проход по загрузчику данных, обновляет веса модели
    методом обратного распространения ошибки и возвращает средние потерю
    и точность за эпоху.

    Модель переводится в режим train(), прогресс выводится через tqdm.

    Args:
        model: (torch.nn.Module) Обучаемая модель PyTorch.
        loader: (torch.utils.data.DataLoader) Загрузчик данных
        optimizer: (torch.optim.Optimizer) Оптимизатор (SGD или Adam)
        criterion: (callable) Функция потерь (nn.CrossEntropyLoss)
        device:  (torch.device) = ('cpu' или 'cuda').

    Returns:
        tuple: [float, float] (epoch_loss, epoch_acc), где:
             - epoch_loss = средняя потеря за эпоху
             - epoch_acc = доля правильных предсказаний
    """

    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc='Training'):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """
    Оценивает модель на заданном датасете (валидация или тест).

    Проходит по всем батчам загрузчика, вычисляет функцию потерь и точность,
    возвращая усреднённые метрики по всей выборке. Модель переводится
    в режим eval()  — отключаются dropout и batchnorm в режиме обучения.

    Модель работает в режиме eval(), dropout/batchnorm
    отключены для корректной оценки. Нет обратного распространения
    и обновления весов, Прогресс выводится через tqdm.

    Args:
        model: (torch.nn.Module) Модель PyTorch для оценки.
        loader: (torch.utils.data.DataLoader) Загрузчик
        валидационных/тестовых данных.
        criterion (callable): Функция потерь (например, nn.CrossEntropyLoss).
        device (torch.device): Устройство для вычислений ('cpu' или 'cuda').

    Returns:
        tuple: [float, float] (epoch_loss, epoch_acc), где:
            - epoch_loss = средняя потеря по всей выборке.
            - epoch_acc = точность (доля правильных предсказаний).
    """

    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc='Evaluating'):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)

    # --- Трансформации ---
    # CIFAR-10 — это 32×32, а EfficientNet ожидает минимум 224.
    # Поэтому делаем апскейл до 256 и кроп до 224.
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[
                0.229, 0.224, 0.225,
            ],
        ),
    ])

    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[
                0.229, 0.224, 0.225,
            ],
        ),
    ])

    # --- Датасеты и DataLoader ---
    # download=True — скачает CIFAR-10 из интернета при первом запуске
    train_dataset = datasets.CIFAR10(
        root=str(PROJECT_ROOT / 'data'),
        train=True,
        transform=train_transform,
        download=True,
    )
    test_dataset = datasets.CIFAR10(
        root=str(PROJECT_ROOT / 'data'),
        train=False,
        transform=test_transform,
        download=True,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=64, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=64, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    num_classes = 10
    # ['airplane', 'automobile', 'bird', 'cat',
    classes = train_dataset.classes
    # 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    print('Classes:', classes)

    # --- Модель EfficientNet-B0 ---
    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1,
    )

    # Заменяем классификатор на свой (для 10 классов)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    model = model.to(device)

    # Сначала обучаем только классификатор (transfer learning)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier[1].parameters():
        param.requires_grad = True
    optimizer = optim.AdamW(
        model.classifier[1].parameters(), lr=1e-3,  weight_decay=1e-4,
    )

    # Опционально: разморозить всю сеть и дообучить с меньшим LR
    # for param in model.parameters():
    #    param.requires_grad = True
    # optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    criterion = nn.CrossEntropyLoss()

    # --- Цикл обучения ---
    num_epochs = 5

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
        )
    val_loss, val_acc = evaluate(model, test_loader, criterion, device)

    print(
        f"Epoch {epoch + 1}/{num_epochs} | "
        f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
        f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}",
    )

    weights_path = PROJECT_ROOT / 'torch_model' / 'efficientnet_cifar10.pth'
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights_path)


if __name__ == '__main__':
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    main()


# Важные нюансы именно для CIFAR‑10 + EfficientNet
# Размер изображений: CIFAR‑10 — 32×32,
# EfficientNet‑B0 ожидает минимум 224×224.
# Поэтому обязательно делаем Resize(256) + Crop(224).
# Это сильно влияет на качество.
# Нормализация: используем mean/std от ImageNet,
# потому что веса предобучены на нём.
# Скорость и память: из‑за апскейла
# и большой сети обучение будет медленнее,
# чем на простой CNN для CIFAR‑10,
# но зато это хороший пример transfer learning.
# Точность: на 5 эпохах можно получить
# ~80–85% accuracy; если разморозить и дообучить
# всю сеть, будет ещё лучше.
