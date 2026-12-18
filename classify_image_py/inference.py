# from __future__ import annotations
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
import torchvision.transforms as transforms
from PIL import Image
from torchvision import models


@lru_cache(maxsize=1)
def load_model():
    """Загружает обученные веса при первом запросе на предсказание."""
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, len(classes))
    path_model = PROJECT_ROOT / 'torch_model' / 'efficientnet_cifar10.pth'
    model.load_state_dict(
        torch.load(path_model, map_location=device, weights_only=True),
    )
    model.to(device)
    model.eval()
    return model


def predict_image(path_infer_file):
    """
    Выполняет предсказание класса для одиночного изображения.
    Загружает изображение по пути, применяет предобработку,
    прогоняет через модель и возвращает предсказанный
    класс вместе с уверенностью модели.

    Изображение конвертируется в RGB и применяется
    трансформация `transform`.  Вычисления выполняются
    в режиме torch.no_grad() (без вычисления градиентов).
    Для формирования батча размерность добавляется
    через unsqueeze(0). Модель загружается при первом вызове функции.
    При ошибке открытия файла
    (неверный путь, неподдерживаемый формат) будет выброшено
    исключение от PIL (например, FileNotFoundError, UnidentifiedImageError).

    Args:
        path_infer_file:  str or os.PathLik. Путь к файлу ("data/cat.jpg")

    Returns:
        pred_class: str  Метка предсказанного класса
        confidence: float  Вероятность (0..1).
    """

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[
                0.229, 0.224, 0.225,
            ],
        ),
    ])

    img = Image.open(path_infer_file).convert('RGB')
    x = transform(img).unsqueeze(0).to(device)
    model = load_model()

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        conf, pred = torch.max(probs, 1)

    pred_class = classes[pred.item()]
    confidence = conf.item()
    return pred_class, confidence


def main():
    # Для теста можно взять любое изображение из CIFAR-10 (они в
    # ./data/cifar-10-batches-py/*.bin не в виде картинок).
    # Проще протестировать на внешнем JPG
    # (например, скачать картинку самолёта).

    label, conf = predict_image(path_infer_file)
    print(f"Predicted: {label} (confidence: {conf:.3f})")


if __name__ == '__main__':

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    classes = [
        'airplane', 'automobile', 'bird', 'cat',
        'deer', 'dog', 'frog', 'horse', 'ship', 'truck',
    ]
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    path_infer_file = PROJECT_ROOT / 'test_image' / 'test_image.jpg'

    main()
