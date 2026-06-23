import pandas as pd
import mysql.connector
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. Connect to MySQL Database
print("Connecting to database...")
db_connection = mysql.connector.connect(
host="localhost",
user="root", # Change this if your MySQL username is different
password="wtcccd%34", # Put your real MySQL Workbench password here!
database="telecom_project"
)

# 2. Extract Data
print("Pulling data from MySQL...")
query = "SELECT * FROM churn_data"
df = pd.read_sql(query, con=db_connection)

# 3. Transform Data (Cleaning)
print("Cleaning data...")
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.fillna(0, inplace=True)

# 4. Train the Machine Learning Model
print("Training the machine learning model...")
X = df[['tenure', 'MonthlyCharges', 'TotalCharges']]
y = df['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

print(f"\nSUCCESS! Model Training Complete.")
print(f"Accuracy: {model.score(X_test, y_test) * 100:.2f}%")


# 5. Identify High-Risk Customers and save to CSV
df["churn_probability"] = model.predict_proba(X)[:, 1]
high_risk_customers = df[df["churn_probability"] > 0.7].copy()
high_risk_customers.to_csv("high_risk_customers.csv", index=False)
print(f"Exported {len(high_risk_customers)} high-risk customers to 'high_risk_customers.csv'")