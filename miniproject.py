import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

# -------------------------------
# LOAD DATASET
# -------------------------------
df = pd.read_excel(r"C:\Users\welcome\Downloads\weather_dataset_advanced.xlsx")

print("\n📊 Dataset Loaded Successfully!")
print(df.head())

# -------------------------------
# ADD RAINFALL COLUMN (LOGIC)
# -------------------------------
# Simple rule-based rainfall (for project purpose)
df['rainfall'] = (df['humidity'] > 75).astype(int)

# -------------------------------
# FEATURES & TARGET
# -------------------------------
X = df[['humidity', 'wind_speed', 'pressure']]
y_temp = df['temperature']
y_rain = df['rainfall']

# -------------------------------
# SPLIT DATA
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_temp, test_size=0.2, random_state=42
)

# -------------------------------
# MODEL TRAINING (TEMPERATURE)
# -------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -------------------------------
# PREDICTIONS
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# METRICS
# -------------------------------
mae = metrics.mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(metrics.mean_squared_error(y_test, y_pred))
r2 = metrics.r2_score(y_test, y_pred)

print("\n📈 Model Evaluation:")
print(f"MAE : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R² : {r2:.2f}")

# -------------------------------
# USER INPUT
# -------------------------------
print("\n🔍 Enter Weather Details:")

humidity = float(input("Humidity: "))
wind_speed = float(input("Wind Speed: "))
pressure = float(input("Pressure: "))

# -------------------------------
# PREDICTION
# -------------------------------
input_data = np.array([[humidity, wind_speed, pressure]])
temp_pred = model.predict(input_data)[0]

# Rainfall prediction (simple logic)
rain_pred = 1 if humidity > 75 else 0

print("\n🌤️ Predicted Temperature:")
print(f"{temp_pred:.2f} °C")

print("\n🌧️ Rainfall Prediction:")
print("Rain Expected 🌧️" if rain_pred == 1 else "No Rain ☀️")

# -------------------------------
# GRAPH 1: ACTUAL vs PREDICTED
# -------------------------------
plt.figure()
plt.plot(y_test.values, label="Actual")
plt.plot(y_pred, label="Predicted")
plt.title("Actual vs Predicted Temperature")
plt.xlabel("Samples")
plt.ylabel("Temperature")
plt.legend()
plt.show()

# -------------------------------
# GRAPH 2: TEMPERATURE TREND
# -------------------------------
plt.figure()
plt.plot(df['temperature'])
plt.title("Temperature Trend (2 Years)")
plt.xlabel("Days")
plt.ylabel("Temperature")
plt.show()

print("\n✅ Project Completed Successfully!") 