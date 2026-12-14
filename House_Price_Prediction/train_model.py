
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load dataset
data = pd.read_csv("dataset/house_data.csv")

# 2. Separate input and output
X = data.drop("price", axis=1)
y = data["price"]

# 3. Identify columns
categorical_features = ["location"]
numerical_features = [
    "area", "bedrooms", "bathrooms", "age"
]

# 4. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("location", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ],
    remainder="passthrough"
)

# 5. Create ML pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ))
])

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Train model
model.fit(X_train, y_train)

# 8. Evaluate model
predictions = model.predict(X_test)

print("Model Training Completed!")
print("MAE:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# 9. Save model
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/house_model.pkl")

print("Model saved successfully!")
