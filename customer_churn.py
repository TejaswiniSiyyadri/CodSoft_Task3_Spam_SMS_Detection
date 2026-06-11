import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
data = pd.read_csv("dataset/Churn_Modelling.csv")
data = data.drop(["RowNumber", "CustomerId", "Surname"], axis=1)
geo_encoder = LabelEncoder()
gender_encoder = LabelEncoder()
data["Geography"] = geo_encoder.fit_transform(data["Geography"])
data["Gender"] = gender_encoder.fit_transform(data["Gender"])
X = data.drop("Exited", axis=1)
y = data["Exited"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
print("\nCustomer Churn Prediction")
credit_score = int(input("Enter Credit Score: "))
geography = input("Enter Geography (France, Germany, Spain): ")
gender = input("Enter Gender (Male/Female): ")
age = int(input("Enter Age: "))
tenure = int(input("Enter Tenure: "))
balance = float(input("Enter Balance: "))
products = int(input("Enter Number of Products: "))
card = int(input("Has Credit Card? (1=Yes, 0=No): "))
active = int(input("Is Active Member? (1=Yes, 0=No): "))
salary = float(input("Enter Estimated Salary: "))
geography = geo_encoder.transform([geography])[0]
gender = gender_encoder.transform([gender])[0]
new_customer = pd.DataFrame([{
    "CreditScore": credit_score,
    "Geography": geography,
    "Gender": gender,
    "Age": age,
    "Tenure": tenure,
    "Balance": balance,
    "NumOfProducts": products,
    "HasCrCard": card,
    "IsActiveMember": active,
    "EstimatedSalary": salary
}])
prediction = model.predict(new_customer)
if prediction[0] == 1:
    print("Prediction: Customer is likely to Churn")
else:
    print("Prediction: Customer is likely to Stay")