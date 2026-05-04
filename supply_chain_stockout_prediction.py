import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# Load the dataset
df = pd.read_excel("retail_supply_chain.xlsx")

# Basic data exploration
print("--- Data Info ---")
print(df.info())
print("\n--- Data Description ---")
print(df.describe())
print("\n--- Data Head ---")
print(df.head())

# Plot 1: Demand vs Supply
plt.figure()
plt.scatter(df["Demand"], df["Supply"])
plt.xlabel("Demand")
plt.ylabel("Supply")
plt.title("Demand vs Supply")
plt.show()

# Plot 2: Stock-out count
plt.figure()
sns.countplot(x="Stock_Out", data=df)
plt.title("Stock-Out Distribution")
plt.show()

# Prepare data for modeling
X = df[["Demand", "Supply", "Lead_Time_Days", "Inventory_Level", "Transportation_Cost"]]
y = df["Stock_Out"]

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the Random Forest model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict stock-outs
y_pred = model.predict(X_test)

# Output evaluation metrics
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))
