import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
data = fetch_california_housing()
X = pd.DataFrame(data.data,columns=data.feature_names)
y = data.target

# Split data into training and testing sets
X_train, X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# Initialize the model 
model = LinearRegression()

# Train model 
print("Training the regression model...")
model.fit(X_train,y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model 
mse = mean_squared_error(y_test,y_pred)
r2= r2_score(y_test,y_pred)

print(f"\nModel Evaluation Metrics:")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared (R2) Score: {r2:.4f}")

# Let's show a few actual vs predicted values for comparison
print("\nSample Predictions vs Actual Values:")
results = pd.DataFrame({'Actual Value': y_test[:5], 'Predicted Value': y_pred[:5]})
print(results)