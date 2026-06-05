# Image Segmentation Classifier (MLP)

This repository contains an end-to-end machine learning project that analyzes and solves a multi-class classification problem. The goal is to classify $3\times3$ pixel regions from various images into 7 distinct textures/objects (brick, sky, foliage, cement, window, path, grass) using a Multi-Layer Perceptron (MLP) neural network.

## Dataset
The project uses the **Statlog (Image Segmentation)** dataset fetched automatically from the official UCI Machine Learning Repository (ID 147). 
* **Instances:** 2086 (after initial cleaning)
* **Features:** 19 continuous numerical attributes
* **Target:** 7 balanced categorical classes

## Pipeline
* **Exploratory Data Analysis (EDA):** Statistical analysis, feature variance check, and Pearson correlation matrices (Heatmaps) to understand data distributions and linear relationships.
* **Data Preprocessing:** Cleaned the dataset of duplicates and missing values, applied `StandardScaler` for normalization, and performed an 80/20 stratified train-test split.
* **Modeling:** Trained an MLP classifier. Hyperparameter tuning was automated using `GridSearchCV` (testing different layer sizes, learning rates, etc., via 3-fold cross-validation).
* **Best Model Architecture:** 1 hidden layer with 19 neurons, learning rate of 0.01, ReLU activation, and Adam optimizer.

## Results
The optimized model achieved an **overall accuracy of 97%** on the unseen test set, indicating highly capable texture recognition. 

## Requirements
```text
pandas
numpy
matplotlib
seaborn
ucimlrepo
scikit-learn