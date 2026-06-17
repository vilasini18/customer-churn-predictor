import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Generate synthetic churn dataset
np.random.seed(42)
n = 1000

data = pd.DataFrame({
    'age': np.random.randint(18, 70, n),
    'tenure_months': np.random.randint(1, 72, n),
    'monthly_charges': np.random.uniform(20, 120, n),
    'total_charges': np.random.uniform(100, 8000, n),
    'num_products': np.random.randint(1, 5, n),
    'has_internet': np.random.choice([0, 1], n),
    'has_phone': np.random.choice([0, 1], n),
    'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], n),
    'payment_method': np.random.choice(['Credit card', 'Bank transfer', 'Electronic check'], n),
})

# Generate churn label
data['churn'] = (
    (data['tenure_months'] < 12) &
    (data['monthly_charges'] > 70) &
    (data['contract_type'] == 'Month-to-month')
).astype(int)

# Save dataset
os.makedirs('data', exist_ok=True)
data.to_csv('data/churn_data.csv', index=False)
print("✅ Dataset created!")

# Encode categorical columns
le = LabelEncoder()
data['contract_type'] = le.fit_transform(data['contract_type'])
data['payment_method'] = le.fit_transform(data['payment_method'])

# Features and target
X = data.drop('churn', axis=1)
y = data['churn']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(f"✅ Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print(classification_report(y_test, y_pred))

# Save model
os.makedirs('model', exist_ok=True)
joblib.dump(model, 'model/churn_model.pkl')
print("✅ Model saved to model/churn_model.pkl")