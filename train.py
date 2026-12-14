
import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    classification_report
)


class RetinaDataset(Dataset):

    def __init__(self, dataframe, image_folder, transform):
        self.data = dataframe.reset_index(drop=True)
        self.image_folder = Path(image_folder)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image_path = self.image_folder / (
            str(row["id_code"]) + ".png"
        )

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        label = int(row["diagnosis"])

        return image, label


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--csv", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    dataframe = pd.read_csv(args.csv)

    train_data, validation_data = train_test_split(
        dataframe,
        test_size=0.2,
        random_state=42,
        stratify=dataframe["diagnosis"]
    )

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    validation_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    train_dataset = RetinaDataset(
        train_data, args.images, train_transform
    )

    validation_dataset = RetinaDataset(
        validation_data, args.images, validation_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size
    )

    model = models.efficientnet_b0(weights="DEFAULT")

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features, 5
    )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.0001
    )

    for epoch in range(args.epochs):

        model.train()
        total_loss = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        model.eval()

        actual = []
        predicted = []

        with torch.no_grad():

            for images, labels in validation_loader:

                images = images.to(device)

                outputs = model(images)
                predictions = outputs.argmax(dim=1)

                actual.extend(labels.tolist())
                predicted.extend(predictions.cpu().tolist())

        accuracy = accuracy_score(actual, predicted)

        macro_f1 = f1_score(
            actual, predicted,
            average="macro",
            zero_division=0
        )

        qwk = cohen_kappa_score(
            actual, predicted,
            weights="quadratic"
        )

        print(f"Epoch: {epoch + 1}")
        print(f"Loss: {total_loss / len(train_loader):.4f}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Quadratic Kappa: {qwk:.4f}")

    Path("artifacts").mkdir(exist_ok=True)

    torch.save(
        model.cpu().state_dict(),
        "artifacts/retinaguard_model.pth"
    )

    print("Model training completed.")
    print(classification_report(
        actual, predicted, zero_division=0
    ))


if __name__ == "__main__":
    main()
