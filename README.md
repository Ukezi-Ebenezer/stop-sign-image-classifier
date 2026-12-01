# Stop Sign Image Classifier
### Binary image classification with transfer learning and ResNet-18

A beginner-friendly computer vision project that trains a deep learning model to classify an image into one of two categories:

- **`stop`** — the image contains a stop sign.
- **`not_stop`** — the image does not contain a stop sign.

The project uses **PyTorch** and a pretrained **ResNet-18** convolutional neural network. Instead of training a large neural network from scratch, it applies **transfer learning**: the pretrained feature-extraction layers are frozen and the final fully connected layer is replaced and trained for the two target classes.

> The main implementation is provided in the Jupyter notebook: [`Building_an_Image_Classifier.ipynb`](Building_an_Image_Classifier.ipynb).

---

## Project overview

Image classification is a computer vision task in which a model learns to assign a label to an image. This project builds a binary classifier that can distinguish images containing stop signs from images that do not.

The workflow covers the main stages of a practical deep learning project:

1. Download and extract the labelled image dataset.
2. Read the annotation file and map images to their class labels.
3. Split each class into training and validation subsets.
4. Resize and normalize images for a pretrained ResNet-18 model.
5. Load the datasets with PyTorch `ImageFolder` and `DataLoader`.
6. Load pretrained ResNet-18 weights and replace its classification head.
7. Train the final layer and monitor validation accuracy.
8. Keep the model weights that achieve the best validation accuracy.
9. Save the trained weights to `model.pt`.
10. Load the saved model and predict the class of a new image.

## Objectives

By completing this project, you will learn how to:

- Prepare and organize an image dataset for supervised learning.
- Work with image annotations and class labels.
- Apply image resizing, tensor conversion, and ImageNet normalization.
- Use a pretrained CNN for transfer learning.
- Freeze model parameters and replace a model's output layer.
- Configure a loss function, optimizer, and learning-rate scheduler.
- Build a training and validation loop in PyTorch.
- Track training loss and validation accuracy.
- Save and reload model weights for inference.
- Run prediction on an image the model has not processed in the training loop.

## Dataset

The notebook downloads the project dataset from the Skills Network-hosted ZIP archive:

[Download the Stop Sign Dataset](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/ExisQFol3hUHktTjm6a51w/final-project-stop-signs-1-2025-04-25-t-06-47-41-058-z.zip)

The dataset contains labelled JPG images for the two classes `stop` and `not_stop`, together with an `_annotations.json` annotation file.

The notebook creates a **90% training / 10% validation split for each class**. The resulting directory layout is:

```text
dataset/
├── train/
│   ├── not_stop/
│   └── stop/
└── val/
    ├── not_stop/
    └── stop/
```

The dataset is downloaded and prepared by the notebook. You do not need to commit the dataset to GitHub. Keeping datasets and generated model checkpoints outside version control makes the repository smaller and easier to clone.

## Model and preprocessing

| Component | Configuration |
|---|---|
| Architecture | ResNet-18 |
| Initial weights | ImageNet pretrained weights |
| Learning approach | Transfer learning / feature extraction |
| Trainable layer | Replaced final fully connected layer |
| Number of classes | 2 |
| Input image size | 224 × 224 pixels |
| Image channels | RGB |
| Normalization mean | `[0.485, 0.456, 0.406]` |
| Normalization standard deviation | `[0.229, 0.224, 0.225]` |
| Loss function | Cross-entropy loss |
| Optimizer | Stochastic Gradient Descent (SGD) |
| Batch size | 32 |
| Epochs | 10 |
| Learning-rate schedule | Cyclic learning rate |

## Results

The saved notebook contains a completed training run with the following validation accuracy by epoch:

| Epoch | Validation accuracy |
|---:|---:|
| 1 | 50% |
| 2 | 85% |
| 3 | 85% |
| 4 | 85% |
| 5 | 90% |
| 6 | 80% |
| 7 | 80% |
| 8 | 85% |
| 9 | 95% |
| 10 | 95% |

**Best recorded validation accuracy: 95%** (epochs 9 and 10 in the notebook's saved run).

These figures describe the run recorded in the submitted notebook. Results can change when the dataset split, runtime, or training configuration changes. Validation accuracy is not a guarantee of performance on every real-world road image.

The notebook also includes a sample inference result for an image classified as `not_stop`.

## Run the project in Google Colab

Google Colab is the recommended environment because it provides a hosted Jupyter notebook runtime and optional GPU acceleration.

### 1. Open the notebook

1. Download or clone this repository.
2. Open [Google Colab](https://colab.research.google.com/).
3. Select **File → Upload notebook**.
4. Upload `Building_an_Image_Classifier.ipynb`.

### 2. Select a runtime

1. Open **Runtime → Change runtime type**.
2. Select **T4 GPU** (or another available GPU) under Hardware accelerator.
3. Click **Save**.

A GPU is recommended for faster training. The notebook can also run on a CPU, but training may take longer.

### 3. Run the notebook

Run the cells from top to bottom. The notebook will:

- Install/import the required libraries.
- Download and extract the dataset.
- Read the annotations and create training/validation folders.
- Preprocess the images.
- Train and validate ResNet-18.
- Save the trained model weights as `model.pt`.
- Plot training loss and validation accuracy.
- Load the saved weights and run a sample prediction.

Allow the dataset download and model training cells to finish before moving to the next section.

### 4. Test with another image

The notebook includes sample images for inference. You can also upload an image in Colab and update `image_path` in the inference section to point to that file.

The model expects an RGB image and applies the same resize and normalization steps used during training.

## Run locally (optional)

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter notebook
```

Open `Building_an_Image_Classifier.ipynb` and run the cells from top to bottom. The notebook's dataset download step requires an internet connection.

For local GPU training, install the PyTorch build that matches your CUDA environment by following the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

## Repository structure

```text
stop-sign-image-classifier/
├── Building_an_Image_Classifier.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

Generated files such as `dataset/` and `model.pt` are excluded from version control by default. The notebook creates them when you run the project.

## Dependencies

- Python 3.9+
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Pillow
- tqdm
- Requests
- ipywidgets
- Jupyter Notebook

Install them with:

```bash
pip install -r requirements.txt
```

## Important implementation notes

The repository notebook is the submitted project notebook. Before presenting this as a production-ready model, consider these improvements:

1. **Learning-rate scheduler:** the notebook creates a `CyclicLR` scheduler but calls `scheduler.step()` once per epoch. PyTorch's `CyclicLR` is normally stepped after each optimizer update (each training batch). Update the training loop if you want the scheduler to follow its intended cycle.
2. **Optional scheduler flag:** the training function calls `scheduler.step()` unconditionally. If `lr_scheduler` is set to `False`, the function should skip that call.
3. **Metric label:** the notebook prints the mean training-batch loss with the text `Validation loss`. It should be labelled training loss, or a separate validation-loss calculation should be added.
4. **Reproducibility:** seed Python's `random` module as well as PyTorch before splitting the dataset if you want repeatable train/validation partitions.
5. **Evaluation:** for a stronger evaluation, add a confusion matrix, precision, recall, F1-score, and a separate test set. The current notebook reports validation accuracy.
6. **Augmentation:** the notebook's explanatory text mentions augmentation, but the active transformation pipeline shown in the implementation uses resizing, tensor conversion, and normalization. Add training-only augmentation if you want to test whether it improves generalization.

These are recommended next steps, not claims that they are already implemented.

## Future improvements

- Add a confusion matrix and per-class precision/recall/F1 metrics.
- Evaluate on a separate test dataset.
- Add data augmentation to the training pipeline and compare results.
- Add a reusable prediction script or a small web interface.
- Compare ResNet-18 with other pretrained architectures.
- Improve reproducibility with fixed seeds and saved experiment configurations.

## Acknowledgements

This project is based on the Skills Network / IBM Skills Network final project exercise, **Building an Image Classifier with Transfer Learning**. The notebook includes the original course attribution.

---

## Author

**Ukezi Ebenezer Nwachukwu**

Computer Science | AI Automation | Software Development

