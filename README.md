# Fashion MNIST Classification — CNN from Scratch & Transfer Learning

**Stack:** Python · PyTorch · torchvision · CUDA

---

## What This Project Covers

Two notebooks exploring the full range of CNN-based image classification — from designing a convolutional network by hand to fine-tuning a production backbone using transfer learning.

| Notebook | Approach | Test Accuracy |
|---|---|---|
| `CNN.ipynb` | Custom CNN (built from scratch) | **87%** |
| `tunedCNN.ipynb` | ResNet-18 — full fine-tune | **94.54%** |
| `tunedCNN.ipynb` | ResNet-18 — feature extraction only | **85.93%** |

Dataset: **Fashion MNIST** — 60K train / 10K test, 10 apparel classes.

---

## Custom CNN — Built from Scratch

No pretrained weights. No borrowed architecture. Every layer designed and reasoned from the input dimensions up.

```
Input (1 × 28 × 28)
 └─ Conv2d(1 → 6, kernel=5)  → ReLU → MaxPool(2×2)   →  6 × 12 × 12
 └─ Conv2d(6 → 16, kernel=5) → ReLU → MaxPool(2×2)   →  16 × 4 × 4
 └─ Flatten                                           →  256
 └─ Linear(256 → 120)        → ReLU
 └─ Linear(120 → 84)         → ReLU
 └─ Linear(84 → 10)
```

The FC input size (256) is derived explicitly from spatial resolution after two pooling stages — not guessed or hardcoded from a template.

**Per-class results:**

| Class | Accuracy |
|---|---|
| Trouser | 96.2% |
| Sandal | 97.4% |
| Sneaker | 95.1% |
| Bag | 96.0% |
| Ankle Boot | 94.5% |
| T-shirt / Shirt / Pullover | 72–78% |

The lower accuracy on shirts and tops reflects real visual ambiguity between those categories — a known challenge in Fashion MNIST that mirrors catalog disambiguation in production systems.

---

## Transfer Learning — ResNet-18

### Preprocessing

Fashion MNIST is grayscale (28×28). ResNet-18 expects 3-channel 224×224 ImageNet-normalized input. The pipeline bridges this intentionally:

```python
transforms.Compose([
    transforms.Resize(224),
    transforms.Grayscale(num_output_channels=3),  # broadcast gray → 3ch
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
```

ImageNet normalization stats are kept deliberately — preserving the statistical context the backbone's weights were trained on.

---

### Full Fine-Tuning — 94.54% accuracy

All layers unfrozen. Final head replaced for 10-class output.

```python
model.fc = nn.Linear(512, 10)
optimizer = SGD(model.parameters(), lr=0.001, momentum=0.9)
scheduler = StepLR(optimizer, step_size=3, gamma=0.1)
```

| Epoch | Train Acc | Test Acc |
|---|---|---|
| 1 | 89.0% | 92.4% |
| 3 | 95.0% | 93.8% |
| 5 | 97.4% | **94.5%** |

The growing train/test gap (97.4% vs 94.5%) is a predictable consequence of full fine-tuning on a small dataset. The LR step-decay at epoch 3 keeps the loss descent controlled.

---

### Feature Extraction — 85.93% accuracy

Backbone fully frozen. Only the classification head is trained.

```python
for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(512, 10)   # trainable head
optimizer = SGD(model.fc.parameters(), lr=0.001, momentum=0.9)
```

| Epoch | Train Acc | Test Acc |
|---|---|---|
| 1 | 79.0% | 83.5% |
| 3 | 84.5% | 85.6% |
| 5 | 85.4% | **85.9%** |

Train and test accuracy track closely throughout — no overfitting. Training is ~3× faster (4.5 min vs 12 min) since gradients are only computed for one linear layer.

---

## When to Use Each Approach

| | Custom CNN | Full Fine-Tune | Feature Extraction |
|---|---|---|---|
| **Accuracy** | 87% | **94.5%** | 85.9% |
| **Training Time** | Fast | Slow | Fast |
| **Overfitting Risk** | Low | Moderate | Very Low |
| **Best For** | Novel domains, full control | Max accuracy with enough data | Fast baselines, small datasets |

---

## Setup

```bash
pip install torch torchvision matplotlib numpy
```

GPU recommended for `tunedCNN.ipynb` — CUDA is detected automatically.
