from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
data = pd.read_csv(ROOT / "data" / "electricity_bill.csv")
X, y = data[["Units"]], data["Bill"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1
)
model = LinearRegression().fit(X_train, y_train)
pred = model.predict(X_test)

print(f"MAE:  {mean_absolute_error(y_test, pred):.2f}")
print(f"MSE:  {mean_squared_error(y_test, pred):.2f}")
print(f"R2:   {r2_score(y_test, pred):.3f}")

(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(model, ROOT / "models" / "electricity_bill_model.joblib")
print("Saved model to models/electricity_bill_model.joblib")
