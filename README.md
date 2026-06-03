# Diabetic Retinopathy Classification Using Convolutional Neural Networks

## Overview

This project implements a Convolutional Neural Network (CNN) for the automated classification of Diabetic Retinopathy (DR) from retinal fundus images. The model is trained to identify the severity level of diabetic retinopathy and classify images into one of five diagnostic categories.

Diabetic Retinopathy is a diabetes-related eye disease that can lead to vision loss if not detected and treated early. This project explores the application of deep learning techniques to assist healthcare professionals by providing an automated image classification system.

## Features

* Image preprocessing and normalization
* Data augmentation for improved generalization
* Train-validation-test dataset splitting
* Custom CNN architecture
* Global Average Pooling for parameter reduction
* Dropout regularization
* Early stopping to prevent overfitting
* Performance evaluation using accuracy and loss metrics
* Prediction on unseen retinal images
* Visualization of training and validation performance

## Dataset

The dataset consists of retinal fundus images labeled according to the severity of diabetic retinopathy.

### Class Labels

| Label | Diagnosis                          |
| ----- | ---------------------------------- |
| 0     | No Diabetic Retinopathy            |
| 1     | Mild                               |
| 2     | Moderate                           |
| 3     | Severe                             |
| 4     | Proliferative Diabetic Retinopathy |


## Project Workflow

```text
Data Preparation
        ↓
Image Preprocessing
        ↓
Train-Test Split
        ↓
Data Augmentation
        ↓
CNN Model Creation
        ↓
Model Training
        ↓
Predictions
        ↓
Model Evaluation
        ↓
Results and Discussion
```

## Model Architecture

The CNN architecture consists of:

1. Rescaling Layer
2. Convolutional Layer (32 Filters)
3. Max Pooling Layer
4. Convolutional Layer
5. Max Pooling Layer
6. Convolutional Layer
7. Max Pooling Layer
8. Global Average Pooling Layer
9. Dropout Layer
10. Output Layer (Softmax)

### Architecture Summary

```text
Input Image (255 × 255 × 3)
          │
          ▼
Rescaling (1/255)
          │
          ▼
Conv2D + ReLU
          │
          ▼
MaxPooling2D
          │
          ▼
Conv2D + ReLU
          │
          ▼
MaxPooling2D
          │
          ▼
Conv2D + ReLU
          │
          ▼
MaxPooling2D
          │
          ▼
GlobalAveragePooling2D
          │
          ▼
Dropout
          │
          ▼
Dense Output Layer (5 Classes)
```

## Technologies Used

* Python
* TensorFlow
* Keras
* NumPy
* Pandas
* Matplotlib
* Scikit-learn

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/tshepisosabelo/diabetic-retinopathy-classification.git
cd diabetic-retinopathy-classification
```

### Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux/macOS**

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Train the Model

```bash
python train.py
```

### Make Predictions

```bash
python predict.py
```

---

## Results

The model is evaluated using:

* Training Accuracy
* Validation Accuracy
* Training Loss
* Validation Loss
* Test Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

Training and validation curves are generated to monitor model performance and detect overfitting.

### Example Results

| Metric              | Value |
| ------------------- | ----- |
| Training Accuracy   | 87%   |
| Test Accuracy       | 69%   |

## Challenges

Some challenges encountered during development include:

* Class imbalance across DR severity levels
* Overfitting due to limited medical imaging data
* Variations in image quality and illumination
* Similar visual characteristics between adjacent severity classes

To address these challenges, data augmentation, dropout regularization, Global Average Pooling, and early stopping were implemented.

---

## Future Improvements

* Implement transfer learning using pretrained architectures
* Address class imbalance through weighted loss functions
* Perform hyperparameter optimization
* Deploy the model as a web application
* Develop a clinical decision-support interface

---

## Repository Structure

```text

├── notebooks/
│   └── experimentation.ipynb
│
├── models/
│   └── trained_model.plt
│
├── results/
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   └── confusion_matrix.png
│
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```
---

## Author

**Tshepiso Motshoene**

BSc Computer Science and Informatics (Artificial Intelligence Specialization)

---

## License

This project is licensed under the MIT License.

Feel free to use, modify, and distribute this project for educational and research purposes.

