import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier


cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'Pedigree', 'Age', 'Outcome']
df = pd.read_excel('diabetes_data.xlsx',names=cols)
for col in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']:
    df[col] = df[col].replace(0, df[col].median())

X = df.drop('Outcome', axis=1)
y = df['Outcome']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)

print("\n--- QUICK PATIENT DIABETES SCREENING ---")
age = float(input("Enter Age: "))
pregnancies = float(input("Number of Pregnancies: "))
glucose = float(input("Glucose Level: "))
bp = float(input("Blood Pressure: "))
bmi = float(input("BMI: "))
pedigree = float(input("Family History Score (0.1 to 1.5): "))

skin = df['SkinThickness'].median()
insulin = df['Insulin'].median()

user_data = pd.DataFrame([[pregnancies, glucose, bp, skin, insulin, bmi, pedigree, age]], columns=X.columns)

user_scaled = scaler.transform(user_data)
prediction = model.predict(user_scaled)[0]
probability = model.predict_proba(user_scaled)[0][1] * 100

print("\n" + "="*35)
print(f"DIAGNOSIS: {'POSITIVE (High Risk)' if prediction == 1 else 'NEGATIVE (Low Risk)'}")
print(f"Statistical Risk Level: {probability:.1f}%")
print("="*35)