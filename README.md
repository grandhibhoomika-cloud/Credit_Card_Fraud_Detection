# 💳 Credit Card Fraud Detection using Machine Learning

## Project Overview

This project detects fraudulent credit card transactions using Machine Learning techniques. Due to the highly imbalanced nature of the dataset, the project focuses on evaluation metrics such as Precision, Recall, F1 Score, and Confusion Matrix rather than relying only on Accuracy.

## Dataset

* Source: Kaggle Credit Card Fraud Detection Dataset
* Total Transactions: 284,807
* Genuine Transactions: 284,315
* Fraud Transactions: 492

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Joblib

## Machine Learning Models

### Logistic Regression

* Precision: 81%
* Recall: 56%
* F1 Score: 66%

### Random Forest Classifier

* Precision: 97%
* Recall: 77%
* F1 Score: 86%

## Key Features

* Data Preprocessing
* Class Imbalance Analysis
* Train-Test Split
* Logistic Regression Model
* Random Forest Model
* Confusion Matrix Analysis
* Feature Importance Analysis
* Interactive Streamlit Dashboard

## Top Important Features

* V17
* V12
* V14
* V10
* V16

## Results

Random Forest significantly outperformed Logistic Regression by improving fraud detection recall from 56% to 77% while maintaining high precision.

## Project Structure

Credit_Card_Fraud_Detection/

├── creditcard.csv

├── fraud_detection.py

├── fraud_detection_model.pkl

├── app.py

└── README.md

## Future Improvements

* Hyperparameter Tuning
* SMOTE for Class Balancing
* XGBoost Implementation
* Real-time Fraud Detection API

## Author

Bhoomika Grandhi
Aspiring AI/ML Engineer
