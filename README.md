# Performance Evaluation of Machine Learning Models on Multiple Datasets

This project is a Streamlit web application that evaluates and compares the performance of different machine learning models (Random Forest, SVM, and Logistic Regression) on multiple datasets. The application provides visualizations and detailed metrics including accuracy, training time, and testing time.

## Project Overview

This application allows users to:
- Select from multiple datasets (Medical Dataset and Banana Quality)
- Compare three different machine learning classifiers
- View performance metrics including accuracy, train time, and test time
- Visualize results through interactive charts

## Installation

### Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

### Install Required Dependencies

In your terminal or command prompt, run the following command to install all required packages:

```bash
pip install streamlit pandas scikit-learn matplotlib numpy
```

Or install them individually:

```bash
pip install streamlit
pip install pandas
pip install scikit-learn
pip install matplotlib
pip install numpy
```

## How to Use

### Running Using Visual Studio Code

Before running the program, ensure the paths to the datasets are correctly specified. The application expects the following CSV files in the same directory:
- `Medicaldataset.csv`
- `banana_quality.csv`

#### Step 1: Install Required Dependencies

In your Visual Studio Code terminal, run the following commands:

```bash
pip install streamlit
pip install scikit-learn
pip install pandas
pip install matplotlib
pip install numpy
```

#### Step 2: Run the Program

Execute the following command in the Visual Studio Code terminal:

```bash
python -m streamlit run streamlit_ml_app.py
```

The application will start and automatically open in your default web browser. If it doesn't open automatically, you can access it at `http://localhost:8501`.

### Running Using Command Line/Terminal

1. Navigate to the project directory
2. Run the Streamlit application:

```bash
streamlit run streamlit_ml_app.py
```

## Features

- **Dataset Selection**: Choose between Medical Dataset and Banana Quality dataset
- **Classifier Selection**: Compare Random Forest, SVM, and Logistic Regression models
- **Performance Metrics**: 
  - Accuracy percentage
  - Training time (in milliseconds)
  - Testing time (in milliseconds)
- **Visualizations**: 
  - Model vs Accuracy chart
  - Train Time vs Model chart
  - Test Time vs Model chart

## Datasets

The application works with the following datasets:

1. **Medical Dataset** (`Medicaldataset.csv`)
   - Features: Various medical indicators (excluding Gender and Age)
   - Target: Result column

2. **Banana Quality** (`banana_quality.csv`)
   - Features: Banana quality indicators
   - Target: Quality column

## Models Evaluated

1. **Random Forest Classifier**
2. **Support Vector Machine (SVM)**
3. **Logistic Regression**

All models are evaluated using a 70/30 train-test split with a random state of 42 for reproducibility.

## Usage Instructions

1. Open the application in your web browser
2. Use the sidebar to:
   - Select a dataset from the dropdown menu
   - Select a classifier to view detailed results
3. View the performance visualizations and metrics displayed on the main page
4. Examine the detailed results for your selected classifier at the bottom of the page

## Contributors

- MUHAMAD HAZAMI BIN JAMIL (Leader)
- LOK YONG XUE
- TAN KAH JUN

## Course Information

This project is part of **CNS3102 Python Programming**.

