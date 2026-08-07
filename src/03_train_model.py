import sqlite3
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler

db_path = "../risklens.db"

# 1. Query the relevant data from SQLite
# We use a JOIN to pull features from both customers and loans tables
query = """
SELECT 
    c.annual_inc, 
    c.emp_length, 
    c.home_ownership, 
    l.loan_amnt, 
    l.int_rate, 
    l.purpose, 
    ls.status
FROM customers c
JOIN loans l ON c.customer_id = l.customer_id
JOIN loan_status ls ON l.loan_id = ls.loan_id
WHERE ls.status IN ('Fully Paid', 'Charged Off', 'Default')
"""

print("Fetching data from SQLite database...")
with sqlite3.connect(db_path) as conn:
    df = pd.read_sql(query, conn)

print(f"Data fetched! Shape: {df.shape}")

# 2. Feature Engineering & Cleaning
print("Engineering features and cleaning data...")
# Create binary target variable (1 for default, 0 for paid)
df['is_default'] = df['status'].apply(lambda x: 1 if x in ['Charged Off', 'Default'] else 0)
df = df.drop(columns=['status'])

# Clean employment length (convert strings like '10+ years' to integers)
df['emp_length'] = df['emp_length'].str.extract(r'(\d+)').astype(float)
df['emp_length'] = df['emp_length'].fillna(0) # Assume missing means 0 years

# Handle Missing Income
df['annual_inc'] = df['annual_inc'].fillna(df['annual_inc'].median())

# Create a Debt-to-Income (DTI) proxy feature
df['loan_to_income'] = df['loan_amnt'] / (df['annual_inc'] + 1) # +1 prevents division by zero

# Convert categorical text into numeric columns (One-Hot Encoding)
df = pd.get_dummies(df, columns=['home_ownership', 'purpose'], drop_first=True)

# 3. Train/Test Split
# We take a sample to speed up training for the local environment
df_sample = df.sample(n=250000, random_state=42) 

X = df_sample.drop(columns=['is_default'])
y = df_sample['is_default']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale the numerical features (Logistic Regression performs better with scaled data)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train the Model
print("Training Logistic Regression model...")
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train_scaled, y_train)

# 5. Evaluate the Model
probs = model.predict_proba(X_test_scaled)[:, 1]
preds = model.predict(X_test_scaled)

print("\n--- Model Evaluation ---")
print(f"ROC-AUC Score: {roc_auc_score(y_test, probs):.4f}")
print("Classification Report:")
print(classification_report(y_test, preds))

# 6. Save the Model and Scaler Artifacts
print("Saving model artifacts to disk...")
with open('../model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('../scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
# Save column names so the Streamlit app knows the exact feature order
with open('../model_columns.pkl', 'wb') as f:
    pickle.dump(X.columns.tolist(), f)

print("Success! Model artifacts (model.pkl, scaler.pkl, model_columns.pkl) are ready for the Streamlit app.")