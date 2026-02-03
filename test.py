import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms as T
from PIL import Image
import os
from model import U2NET_FPN, SegmentationDataset

def load_model(model_path, device, num_classes=2):
    model = U2NET_FPN(in_ch=3, out_ch=num_classes).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.out_ch = num_classes
    model.eval()
    return model

def predict_single_image(model, image_path, device, img_size=224):
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    original_size = image.size

    # Transformations
    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    input_tensor = transform(image).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        outputs = model(input_tensor)
        prediction = outputs[0]  # Use main output

    # Post-process prediction
    prediction = torch.argmax(prediction, dim=1).squeeze().cpu().numpy()

    # Resize prediction to original size
    prediction_resized = np.array(Image.fromarray(prediction.astype(np.uint8)).resize(original_size, resample=Image.NEAREST))

    return prediction_resized

def test_model(model_path, test_images_dir, device, save_dir='predictions'):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    model = load_model(model_path, device)

    image_files = [f for f in os.listdir(test_images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    for image_file in image_files:
        image_path = os.path.join(test_images_dir, image_file)
        prediction = predict_single_image(model, image_path, device)

        # Save prediction
        pred_image = Image.fromarray((prediction * 255).astype(np.uint8))
        pred_path = os.path.join(save_dir, f"pred_{image_file}")
        pred_image.save(pred_path)
        print(f"Prediction saved: {pred_path}")

def visualize_prediction(image_path, prediction, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Original image
    image = Image.open(image_path).convert('RGB')
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    # Prediction
    axes[1].imshow(prediction, cmap='jet')
    axes[1].set_title("Prediction")
    axes[1].axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Test on single image
    model_path = 'autodl-tmp/hjk/256fpn_u2net_lka_ASPP_loss1022/best_model.pth'
    test_image_path = 'path/to/test/image.jpg'  # Update this path

    if os.path.exists(model_path) and os.path.exists(test_image_path):
        model = load_model(model_path, device)
        prediction = predict_single_image(model, test_image_path, device)

        # Visualize result
        visualize_prediction(test_image_path, prediction, 'prediction_result.png')

        # Test on directory of images
        test_images_dir = 'path/to/test/images'  # Update this path
        if os.path.exists(test_images_dir):
            test_model(model_path, test_images_dir, device)
    else:
        print("Model or test image not found. Please check paths.")

if __name__ == "__main__":
    main()