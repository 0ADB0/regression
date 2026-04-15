# California House Price Prediction (Regression)

This project is my introduction to **Regression Analysis** in Machine Learning. 
The objective is to predict the median continuous numerical value of houses in California based on various demographic and structural features.

## 🚀 Overview
Using the **California Housing Dataset** provided by Scikit-Learn, I developed a Machine Learning model that estimates house prices. Unlike classification, which predicts categories, this project focuses on predicting exact numerical values.

## 🛠️ Technologies Used
- **Python**
- **Scikit-Learn** (Machine Learning library)
- **Pandas** (Data manipulation and analysis)

## 📊 Workflow
1. **Data Loading:** Fetched the California Housing dataset using `fetch_california_housing`.
2. **Data Splitting:** Divided the data into training (80%) and testing (20%) sets to ensure unbiased evaluation.
3. **Modeling:** Initialized a `LinearRegression` model.
4. **Training:** Fitted the algorithm with the training data to learn the relationship between features (e.g., number of rooms, average income) and the house price.
5. **Evaluation:** Tested the model using regression-specific metrics such as **Mean Squared Error (MSE)** and **R-squared ($R^2$) Score**.

## 📈 Results Overview
The model successfully learned the underlying trends in the housing market data. The $R^2$ score indicates the variance in the target variable that is predictable from the features, demonstrating the effectiveness of linear models on structured datasets.

---
*Developed as part of my Machine Learning journey.*