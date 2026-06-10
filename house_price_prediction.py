import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load the Kaggle dataset 
# Replace 'train.csv' with the actual path where you downloaded the file
try:
    df = pd.read_csv('train.csv')
except FileNotFoundError:
    print("Error: Please download 'train.csv' from Kaggle and place it in your VS Code workspace directory.")
    exit()

# 2. Select the requested features and target variable
# GrLivArea = Above grade (ground) living area square feet
# BedroomAbvGr = Bedrooms above grade
# FullBath = Full bathrooms above grade
features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
target = 'SalePrice'

X = df[features]
y = df[target]

# 3. Handle any missing data (optional but good practice)
X = X.fillna(X.median())

# 4. Split data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Initialize and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Make predictions on the test set
y_pred = model.predict(X_test)

# 7. Evaluate the model performance
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("--- Model Evaluation Metrics ---")
print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
print(f"R-squared Score: {r2:.4f}")

print("\n--- Model Coefficients ---")
for feature, coef in zip(features, model.coef_):
    print(f"{feature}: ${coef:,.2f} per unit increase")
print(f"Intercept: ${model.intercept_:,.2f}")

# 8. Predict price for a custom sample house
# Example: 2000 sq ft, 3 bedrooms, 2 bathrooms
sample_house = pd.DataFrame([[2000, 3, 2]], columns=features)
predicted_price = model.predict(sample_house)
print(f"\nPredicted price for a 2000 sq ft house with 3 beds and 2 baths: ${predicted_price[0]:,.2f}")

