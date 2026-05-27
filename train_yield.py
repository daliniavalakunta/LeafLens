import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = pd.read_csv("datasets/yield_dataset.csv")

# Input and Output
X = data[['Area', 'Rainfall', 'Fertilizer', 'Temperature']]
y = data['Yield']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open("yield_model.pkl", "wb"))

print("✅ Yield Model Trained Successfully!")