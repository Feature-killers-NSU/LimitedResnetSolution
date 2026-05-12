### Experiment Report: Zero-Order Fine-Tuning Optimization

**Overview**
In this assignment, I conducted a series of empirical experiments to optimize the Zero-Order Fine-Tuning (ZOFT) process. Due to time constraints, exhaustive statistical analysis and extended training runs were limited, so the focus was placed on identifying the most impactful hyperparameter adjustments.

**Scope of Experiments**
The following strategies and configurations were evaluated:
1. Data Augmentation pipelines.
2. Selection of active (trainable) layers.
3. Momentum Strategy for zero-order gradient descent.
4. Variations of `n_batches` and `batch_size`.
5. Weight Initialization techniques for the new classification head (Xavier vs. Kaiming).
6. Learning Rate (LR) scaling.

#### Key Findings (Ranked by Impact)

**1. Learning Rate Scaling (The Crucial Factor)**
The most significant improvements were achieved by manipulating the learning rate. In ZOFT, standard small learning rates (e.g., `1e-3`) fail completely; the accuracy remains identical to the baseline of a randomly initialized head. However, drastically increasing the learning rate to atypically large values (e.g., `lr = 100`) allows the optimization to break through the random noise, yielding a consistent **+0.2% to +0.4%** improvement depending on the specific setup.

**2. Expanding Active Layers**
Unfreezing additional layers beyond the fully connected (`fc`) head provided the second most noticeable boost. Specifically, including weights from the final block of the backbone (`layer4`) added fractional percentage points to the final score, indicating that ZOFT benefits from slightly deeper feature adjustments despite the increased dimensionality.

**3. Data Augmentations**
Applying an aggressive data augmentation pipeline ranked third in usefulness. It provided a regularizing effect that helped stabilize the zero-order gradient estimations during training.

---

### Final Configuration

Based on the empirical findings, the best-performing setup within the given time limits is detailed below:

**Optimization Parameters:**
*   **Learning Rate:** `100`

**Active (Trainable) Layers:**
```python
active_layers = [
    `layer4.0.conv1.weight`,
    `layer4.0.conv2.weight`,
    `layer4.1.conv1.weight`,
    `layer4.1.conv2.weight`,
    `fc.weight`,
    `fc.bias`
]
```

**Data Augmentation Pipeline:**
```python
transforms.Compose([
    T.Resize(224),
    T.RandomHorizontalFlip(),
    T.RandomRotation(50),
    T.ColorJitter(brightness=0.5, contrast=0.2),
    T.ToTensor(),
    T.RandomErasing(p=0.8, scale=(0.02, 0.2)),
    T.Normalize(mean=_CIFAR100_MEAN, std=_CIFAR100_STD)
])
```

