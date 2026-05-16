import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("sales_data.csv")

# Features and target
X = data[['Month']]
y = data['Sales']

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict future sales
future_months = pd.DataFrame({'Month': [11, 12, 13]})

predictions = model.predict(future_months)

print("Predicted Sales:")
for i, pred in enumerate(predictions):
    print(f"Month {11+i}: {pred:.2f}")

# Visualization
plt.scatter(X, y)

plt.plot(X, model.predict(X))

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Sales Prediction")

plt.show()