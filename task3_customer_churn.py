# ==========================================================
# TASK 3: CUSTOMER CHURN PREDICTION
# ==========================================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import pickle

print("--- Aakhri Task Shuru! Customer Churn Prediction ---")

# Step 1: Dataset ko padhna
try:
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    print("Step 1: Dataset load ho gaya!")
except FileNotFoundError:
    print("Galti: 'WA_Fn-UseC_-Telco-Customer-Churn.csv' file CODSOFT folder mein nahi mili.")
    exit()

# Step 2: Data ko saaf karna
# TotalCharges mein jo khaali jagah hai, usey bhar rahe hain
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
# customerID zaroori nahi, use hata rahe hain
df = df.drop("customerID", axis=1)
print("Step 2: Data saaf ho gaya.")

# Step 3: Text wale data ko numbers mein badalna
# Model sirf numbers samajhta hai
le = LabelEncoder()
for column in df.columns:
    if df[column].dtype == 'object':
        df[column] = le.fit_transform(df[column])
print("Step 3: Saara data numbers mein badal gaya.")

# Step 4: Input (X) aur Output (y) ko alag karna
X = df.drop('Churn', axis=1)
y = df['Churn']

# Step 5: Data ko training aur testing mein baantna
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Step 4: Data training aur testing ke liye taiyaar.")

# Step 6: Model ko train karna
print("Step 5: Model seekhna shuru kar raha hai...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Step 6: Model ne seekh liya hai!")

# Step 7: Model ka test lena
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\n--- Model ka Result ---")
print(f"Model ki Accuracy: {accuracy * 100:.2f}%")
print("\n'1' matlab customer chhod kar chala gaya:")
print(classification_report(y_test, y_pred))

# Step 8: Model ko save karna
with open("churn_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("\nStep 7: Model save ho gaya hai. Task 3 Poora Hua!")
