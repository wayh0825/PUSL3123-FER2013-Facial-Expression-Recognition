# PUSL3123 - Facial Expression Recognition Using Deep Learning

## 1. Project Overview

This project implements a Facial Expression Recognition (FER) system using Convolutional Neural Networks (CNNs) and the FER2013 dataset.

The system identifies seven human facial expressions from grayscale facial images.

The seven expression classes are:

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

## 2. Technologies Used

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## 3. Dataset

The project uses the FER2013 facial expression dataset.

- Image size: 48 × 48 pixels
- Image format: Grayscale
- Number of classes: 7
- Total training images: 28,709

The dataset is not included in this repository.

Organize the dataset using the following folder structure:

```text
data/
└── FER2013/
    └── train/
        ├── angry/
        ├── disgust/
        ├── fear/
        ├── happy/
        ├── neutral/
        ├── sad/
        └── surprise/
```

## 4. Installation

Clone the repository:

```bash
git clone https://github.com/wayh0825/PUSL3123-FER2013-Facial-Expression-Recognition.git
```

Navigate to the project directory:

```bash
cd PUSL3123-FER2013-Facial-Expression-Recognition
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 5. Experiments

The project includes the following experiments:

1. Baseline CNN
2. Dropout Regularization
3. Batch Normalization
4. Data Augmentation
5. SGD Optimizer

The experiments evaluate model performance using training and validation metrics.

## 6. Webcam Facial Expression Recognition

The project also includes a real-time facial expression recognition feature using a webcam.

The webcam implementation uses:

- OpenCV Haar Cascade for face detection.
- PyTorch CNN model for expression prediction.
- 48 × 48 grayscale face images.
- Softmax probabilities for confidence estimation.

Run the webcam application:

```bash
python src/webcam.py
```

Press **Q** to close the webcam window.

The webcam application uses the trained model checkpoint:

```text
results/models/augmentation_best.pth
```

## 7. Results

Experiment results are stored in the `results/` directory.

```text
results/
├── figures/
├── metrics/
└── models/
```

- `figures/` contains training curves and confusion matrices.
- `metrics/` contains experiment history CSV files.
- `models/` contains trained model checkpoints.

The Data Augmentation experiment achieved the highest validation accuracy of approximately **59.44%** among the experiments conducted.

## 8. Project Structure

```text
PUSL3123-FER2013-Facial-Expression-Recognition/
│
├── data/
├── results/
│   ├── figures/
│   ├── metrics/
│   └── models/
│
├── src/
│   ├── data/
│   │   └── dataset.py
│   │
│   ├── models/
│   │   ├── baseline_cnn.py
│   │   ├── batchnorm_cnn.py
│   │   └── dropout_cnn.py
│   │
│   ├── train_baseline.py
│   ├── train_dropout.py
│   ├── train_batchnorm.py
│   ├── train_augmentation.py
│   ├── train_optimizer.py
│   └── webcam.py
│
├── requirements.txt
└── README.md
```

## 9. Team Project

This project was developed as part of the PUSL3123 coursework.

Each team member contributes to the implementation, experimentation, evaluation, and documentation of the facial expression recognition system.