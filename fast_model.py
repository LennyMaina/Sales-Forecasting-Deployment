from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

model = joblib.load('sales.joblib')
sale = FastAPI(title='Sales API')

class SalesFeatures(BaseModel):
    Marketing_Spend: float
    Store_Size: float
    Month_Number: int

@sale.get('/')
def root():
    return {'message': 'Sales API online!!!'}

@sale.post('/predict')
def predict_sales(data: SalesFeatures):
    x = np.array([[data.Marketing_Spend, data.Store_Size, data.Month_Number]])
    prediction = model.predict(x)[0]
    return {'predicted_sales': float(prediction)}
