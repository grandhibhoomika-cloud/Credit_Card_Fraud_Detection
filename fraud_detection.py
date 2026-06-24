import pandas as pd
df=pd.read_csv("creditcard.csv")
print(df.shape)
print(df.head())
print(df.columns)
print(df["Class"].value_counts())
x = df.drop("Class", axis=1)

y = df["Class"]

print("x shape:", x.shape)
print("y shape:", y.shape)

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

print("x_train:", x_train.shape)
print("x_test:", x_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("First 20 Predictions:")
print(y_pred[:20])

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print(cm)

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(x_train, y_train)

print("Random Forest Training Completed")

rf_pred = rf_model.predict(x_test)

from sklearn.metrics import classification_report

print(classification_report(y_test, rf_pred))

feature_importance = pd.DataFrame({
    "Feature": x.columns,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance.head(10))
print("Model Training Completed")
import joblib

joblib.dump(rf_model, "fraud_detection_model.pkl")

print("Model Saved Successfully!")
