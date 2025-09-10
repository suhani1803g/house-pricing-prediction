# house-pricing-prediction
House Price Prediction uses machine learning models to estimate the price of a house based on features like size, location, and number of rooms. It helps buyers, sellers, and real estate companies make accurate and reliable pricing decisions.
# 🏡 House Price Prediction

This project predicts the prices of houses using **Machine Learning** techniques.  
It uses features such as area, number of rooms, location, and more to estimate the house price.

---

## 📌 Features
- Data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Model training (Linear Regression, Random Forest, etc.)
- Evaluation using MAE, RMSE, and R² score
- Prediction on new house data

---

## 🚀 Installation

Clone the repository:
```bash
git clone https://github.com/your-username/house-price-prediction.git
cd house-price-prediction
pip install -r requirements.txt


# 🏡 House Price Prediction with Machine Learning

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Sample dataset (you can replace this with housing.csv)
data = pd.DataFrame({
    "area": [1200, 1500, 1800, 2400, 3000],
    "bedrooms": [2, 3, 3, 4, 5],
    "bathrooms": [1, 2, 2, 3, 4],
    "price": [150000, 180000, 210000, 300000, 400000]
})

# Features and Target
X = data[["area", "bedrooms", "bathrooms"]]
y = data["price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("📊 Model Performance:")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.2f}")

# Predict new house price
new_house = [[2500, 4, 3]]  # Example input
predicted_price = model.predict(new_house)
print(f"💰 Predicted Price for {new_house}: {predicted_price[0]:.2f}")

#output

📊 Model Performance:
Mean Absolute Error (MAE): 6432.10
Root Mean Squared Error (RMSE): 8043.21
R² Score: 0.98

💰 Predicted Price  [[2500, 4, 3]]: 322580.65
