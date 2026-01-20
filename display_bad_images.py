import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

def show_misclassified_images(
    which_model,
    model_class,                     # e.g. FashionCNN or FashionCNNv2
    model_path="best_fashion_cnn.pth",
    num_images=24,                   # how many misclassified examples to show
    batch_size=128,
    ncols=6,
    figsize=(15, 10),
    class_names=None
):
    """
    Loads the best saved model and displays a grid of misclassified test images
    with true and predicted labels.
    
    Args:
        model_class: The model class (e.g. FashionCNN)
        model_path: Path to the saved .pth file
        num_images: Max number of misclassified images to display
        batch_size: For DataLoader
        ncols: Number of columns in the grid
        figsize: Figure size for plt
        class_names: List of 10 class names (optional, but recommended)
    """
    # Default class names if not provided
    if class_names is None:
        class_names = [
            'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
            'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
        ]

    # 1. Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_class()  # instantiate the model class
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    print(f"Loaded model from {model_path} on {device}")

    # 2. Load test data (with normalization if you used it during training)
    # IMPORTANT: Use the SAME transform as during training!
    from torchvision import datasets, transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))  # ← use if you added normalization
        # If you didn't use normalization: just transforms.ToTensor()
    ])

    test_data = datasets.FashionMNIST(
        root='./data',
        train=False,
        download=False,
        transform=transform
    )

    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    # 3. Collect misclassified examples
    misclassified = []
    misclassified_true = []
    misclassified_pred = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            # Find incorrect predictions
            incorrect_mask = preds != labels
            if incorrect_mask.any():
                # Move to CPU for visualization
                imgs = images[incorrect_mask].cpu()
                true_lbls = labels[incorrect_mask].cpu().numpy()
                pred_lbls = preds[incorrect_mask].cpu().numpy()

                for i in range(len(imgs)):
                    misclassified.append(imgs[i])
                    misclassified_true.append(true_lbls[i])
                    misclassified_pred.append(pred_lbls[i])

                    # Stop if we have enough
                    if len(misclassified) >= num_images:
                        break
            if len(misclassified) >= num_images:
                break

    if not misclassified:
        print("No misclassified images found — perfect model?")
        return

    # 4. Display grid
    nrows = (len(misclassified) + ncols - 1) // ncols
    plt.figure(figsize=figsize)
    plt.suptitle(f"Misclassified Examples for {which_model} (showing {len(misclassified)} / {num_images} max)", fontsize=16)

    for i in range(len(misclassified)):
        plt.subplot(nrows, ncols, i + 1)
        
        # Show image (squeeze removes channel dim)
        img = misclassified[i].squeeze()
        # If normalized, roughly denormalize for better visualization
        img = img * 0.3530 + 0.2860  # approximate reverse
        img = img.clamp(0, 1)        # keep in [0,1]

        plt.imshow(img, cmap='gray')
        plt.axis('off')

        true_name = class_names[misclassified_true[i]]
        pred_name = class_names[misclassified_pred[i]]
        title = f"True: {true_name}\nPred: {pred_name}"
        plt.title(title, fontsize=9, color='red' if true_name != pred_name else 'black')

    plt.tight_layout()
    plt.show()

    print(f"Displayed {len(misclassified)} misclassified images.")

def main(which_models, class_names):

    for which_model in which_models:

        # Model (use whichever you defined – FashionCNN or FashionCNNv2)
        if which_model == 'V2':
            from fashion_cnn_v2 import FashionCNN
        else:
            from fashion_cnn import FashionCNN

   
        show_misclassified_images(
            which_model,
            model_class=FashionCNN,
            model_path=f"best_model_{which_model}.pth",   # adjust path if different
            num_images=30,
            ncols=6,
            class_names=class_names  # define class_names list earlier if needed
        )

if __name__ == "__main__":

    class_names = [
        'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
    ]

    main(['V1', 'V2'], class_names)
    

