# U²-MFALNet: High-Resolution Bioturbation Segmentation

A deep learning framework for automated, continuous quantification of bioturbation intensity in carbonate core images.

##  Features

- **Continuous Quantification**: Transforms bioturbation analysis from discrete grading to continuous intensity profiles
- **Multi-scale Architecture**: Integrates FPN, ASPP, and LSKA modules for superior feature extraction
- **Boundary-Aware Segmentation**: Surface-aware loss function for precise edge detection
- **High Accuracy**: Achieves 90.85% mIoU on complex carbonate core images

##  Requirements

```
# Install dependencies
pip install -r requirements.txt
```

##  Installation

```
# Clone repository
git clone https://github.com/your-username/u2-mfalnet.git
cd u2-mfalnet

# Install package
pip install -e .
```

## Quick Start

### 1. Data Preparation

Organize your data in the following structure:

```
datasets/
├── train_images/
├── train_labels/
├── val_images/
└── val_labels/
```

### 2. Training

```
# Basic training
python scripts/train.py

# Training with custom config
python scripts/train.py --config configs/custom.yaml
```

### 3. Inference

```
# Predict on single image
python scripts/predict.py --model path/to/model.pth --image path/to/image.jpg

# Batch prediction
python scripts/predict.py --model path/to/model.pth --input_dir path/to/images --output_dir path/to/predictions
```

##  Configuration

Modify `config.yaml`for your needs:

```
data:
  img_size: 224
  batch_size: 8
  
model:
  num_classes: 2
  
training:
  epochs: 200
  learning_rate: 0.001
```

## Performance

| Model          | mIoU       | Bio IoU    | Parameters |
| -------------- | ---------- | ---------- | ---------- |
| **U²-MFALNet** | **90.85%** | **87.51%** | 58.07M     |
| U-Net          | 81.81%     | 76.38%     | 24.89M     |
| DeepLabV3      | 76.92%     | 67.81%     | 54.71M     |

##  Usage Examples

### Basic Prediction

```
from inference import Predictor

# Load model
predictor = Predictor('path/to/model.pth')

# Predict single image
prediction = predictor.predict('core_image.jpg')
bi_value = predictor.calculate_bi(prediction)
print(f"Bioturbation Index: {bi_value:.2f}%")
```

### Training from Scratch

```
from training.trainer import Trainer
import yaml

# Load config
with open('configs/default.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Initialize trainer
trainer = Trainer(config)

# Start training
results = trainer.train()
```

### Custom Dataset

```
from utils.data_utils import SegmentationDataset
from torch.utils.data import DataLoader

# Create dataset
dataset = SegmentationDataset(
    images_dir='path/to/images',
    masks_dir='path/to/masks',
    img_size=224
)

# Create data loader
loader = DataLoader(dataset, batch_size=8, shuffle=True)
```

## Advanced Features

### Multi-GPU Training

```
python -m torch.distributed.launch --nproc_per_node=4 scripts/train.py
```

### Model Evaluation

```
python scripts/evaluate.py --model path/to/model.pth --test_dir path/to/test_data
```

### Export Results

```
from inference.visualization import plot_training_curves, visualize_prediction

# Plot training history
plot_training_curves('training_results.csv', save_path='training_curves.png')

# Visualize prediction
visualize_prediction('image.jpg', prediction, save_path='result.png')
```

## Applications

- **Reservoir Characterization**: Quantify bioturbation impact on porosity/permeability
- **Paleoenvironment Analysis**: Reconstruct sedimentary environments
- **Stratigraphic Correlation**: Identify key surfaces and sequences
- **Reservoir Modeling**: Input for geological and flow simulation models

##  Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

- Jia-Kang He: 212309010024@home.hpu.edu.cn

## 

