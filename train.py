import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression

df = pd.read_csv(r"C:\Users\asus\OneDrive\Desktop\GCP\MLops\DATA.csv")

x = df [['hours']]
y = df [['marks']]

model = LinearRegression()

model.fit(x,y)

joblib.dump(model,"model.pkl")

print("Model trainded Successfully")



