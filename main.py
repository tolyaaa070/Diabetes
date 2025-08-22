from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

class DiabeticSchema(BaseModel):
    Pregnancies: float
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: float

diabetes_app = FastAPI()

@diabetes_app.post('/predict/')
async def check_score(diabet : DiabeticSchema):
    dict_diabet = diabet.dict()

    features = list(dict_diabet.values())
    scaled = scaler.transform([features])
    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0][1]


    return {'pred' : bool(pred),
            'prob' : round(prob)}

if __name__ == '__main__':
    uvicorn.run(diabetes_app, host='127.0.0.1' , port = 8000)

