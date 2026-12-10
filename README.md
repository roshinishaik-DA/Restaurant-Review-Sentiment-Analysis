# Restaurant Review Sentiment Analysis using Naive Bayes

## Project Overview

This project aims to classify restaurant reviews into Positive and Negative sentiments using Natural Language Processing (NLP) and Naive Bayes classification algorithms.

## Business Objective

To automatically understand customer feedback and identify whether customers are satisfied or dissatisfied with restaurant services.

## Dataset Information

* Dataset: Restaurant_Reviews.tsv
* Total Records: 1,000
* Input Feature: Review
* Target Variable: Liked
* 1 = Positive Review
* 0 = Negative Review

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* NLTK
* Scikit-learn
* Streamlit

## Project Workflow

1. Data Understanding
2. Exploratory Data Analysis (EDA)
3. Data Cleaning and Text Preprocessing
4. Feature Engineering
5. Train-Test Splitting
6. Text Vectorization
7. Naive Bayes Model Building
8. Model Evaluation
9. Sentiment Prediction
10. Model Saving and Deployment

## Text Vectorization Techniques

* Bag of Words (CountVectorizer)
* TF-IDF (TfidfVectorizer)
* Binary Word Features

## Machine Learning Models

* Multinomial Naive Bayes with CountVectorizer
* Multinomial Naive Bayes with TF-IDF
* Bernoulli Naive Bayes with Binary Features

## Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* Classification Report

## Deployment

The selected model is prepared for deployment using Streamlit, allowing users to enter restaurant reviews and receive sentiment predictions.

## Author

Shaik Roshini
