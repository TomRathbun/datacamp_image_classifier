# Load datasets
import torch
from torchvision import datasets
import torchvision.transforms as transforms
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from torchmetrics import Precision, Recall, Accuracy

def load_data(down_load=False):

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.2860,), std=(0.3530,))  # FashionMNIST statistics
    ])

    train_data = datasets.FashionMNIST(root='./data', train=True, download=down_load, transform=transform)
    test_data  = datasets.FashionMNIST(root='./data', train=False, download=down_load, transform=transform)

    return train_data, test_data

def train(which_models, epochs=2, lr=0.001, batch_size=64):
    train_data, test_data = load_data(False)
    
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0)  # safer for DataCamp
    test_loader  = DataLoader(test_data,  batch_size=256, shuffle=False, num_workers=0)

    for which_model in which_models:
        # Model loading
        if which_model == 'V2':
            from fashion_cnn_v2 import FashionCNN  # adjust if needed
            model = FashionCNN()
        else:
            from fashion_cnn import FashionCNN
            model = FashionCNN()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        print(f"Training {which_model} on: {device}")
        print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        best_model_path = f"best_model_{which_model}.pth"
        best_acc = 0.0

        # Metrics (will compute once at the end)
        metric_accuracy  = Accuracy(task="multiclass", num_classes=10)
        metric_precision = Precision(task="multiclass", num_classes=10, average=None)
        metric_recall    = Recall(task="multiclass", num_classes=10, average=None)

        # Lists for final predictions (submission requirement)
        predictions = []
        true_labels = []

        print(f"\nStarting training for {which_model}...\n")

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            correct = total = 0

            for features, labels in train_loader:
                features, labels = features.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(features)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * features.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            train_loss = running_loss / total
            train_acc = 100. * correct / total

            # Validation (for checkpointing)
            model.eval()
            val_correct = val_total = 0
            with torch.no_grad():
                for features, labels in test_loader:
                    features, labels = features.to(device), labels.to(device)
                    outputs = model(features)
                    _, preds = torch.max(outputs, 1)
                    val_total += labels.size(0)
                    val_correct += (preds == labels).sum().item()

            val_acc = 100. * val_correct / val_total

            print(f"Epoch [{epoch}/{epochs}] | Train Loss: {train_loss:.4f} | "
                  f"Train Acc: {train_acc:.2f}% | Test Acc: {val_acc:.2f}%")

            # Save best model
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), best_model_path)
                print(f"  → New best model saved (test acc: {val_acc:.2f}%)")

        print(f"\nTraining finished for {which_model}. Best test acc: {best_acc:.2f}%")

        # ─── FINAL EVALUATION ON BEST MODEL ───────────────────────────────
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        model.eval()

        metric_accuracy.reset()
        metric_precision.reset()
        metric_recall.reset()

        predictions.clear()
        true_labels.clear()

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)

                metric_accuracy(preds, labels)
                metric_precision(preds, labels)
                metric_recall(preds, labels)

                predictions.extend(preds.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())

        # Compute overall accuracy (still needed)
        accuracy = metric_accuracy.compute().item()

        # Get per-class precision & recall (no averaging)
        precision_per_class = metric_precision.compute()   # tensor of shape [10]
        recall_per_class    = metric_recall.compute()      # tensor of shape [10]

        # Force to list of floats
        precision_values = precision_per_class.tolist()   # [0.85, 0.99, ...]
        recall_values    = recall_per_class.tolist()

        # FashionMNIST class names (in correct order 0–9)
        class_names = [
            'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
            'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
        ]
        # Then create the dict
        precision = {class_names[i]: precision_values[i] for i in range(10)}
        recall    = {class_names[i]: recall_values[i]    for i in range(10)}

        # Optional: print to verify format matches slide example
        print("Final Test Accuracy:", accuracy)
        print("\nPer-class Precision:")
        print(precision)
        print("\nPer-class Recall:")
        print(recall)

if __name__ == "__main__":
    train(['V1', 'V2'], epochs=2)  # or just ['V2'] if you want faster
   