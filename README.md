---
title: Pneumonia Classification CNN
emoji: 🫁
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# Pneumonia Classification Using a Customized CNN

## Project Overview

This project implements a customized Convolutional Neural Network
for binary classification of chest X-ray images.

The model predicts:

- Normal
- Pneumonia

The application allows users to upload chest X-ray images and
receive model-generated class probabilities.

## Architecture

- Input: 128x128 grayscale images
- Convolutional layers: 32, 64 and 128 filters
- Activation: ReLU
- Pooling: MaxPooling2D
- Batch normalization
- Flatten layer
- Dropout: 0.5
- Dense layer: 128 neurons
- Output: Sigmoid

## Dataset

Chest X-ray Images (Pneumonia), Kaggle.

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

A balanced subset of 400 images was selected:

- 200 Normal
- 200 Pneumonia

The dataset was divided into training, validation and testing
sets using patient-grouped stratified splitting.

## Technologies

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow
- Gradio
- Google Colab
- Hugging Face Spaces

## Running Locally

Install dependencies:

pip install -r requirements.txt

Run:

python app.py

The application will be available at:

http://localhost:7860

## Evaluation

The project reports:

- Accuracy
- Precision
- Recall / Sensitivity
- Specificity
- F1-score
- Confusion matrix
- Training time
- Model size
- Inference time

See the results directory.

## Dataset Reference

Kermany et al. (2018).

Identifying Medical Diagnoses and Treatable Diseases by
Image-Based Deep Learning.

Cell.

## Medical Disclaimer

This project is intended exclusively for academic learning
and research.

The model is not clinically validated and must not be used
to diagnose, treat or guide medical decisions.

Do not upload identifiable patient information.
