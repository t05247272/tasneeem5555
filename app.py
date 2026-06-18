from fastapi import FastAPI
import joblib
import tensorflow as tf
import numpy as np
import pandas as pd
from collections import deque

app = FastAPI()

model = tf.keras.models.load_model("engine_failure_model3.h5")
scaler = joblib.load("scaler.pkl")

WINDOW_SIZE = 30
FEATURES = ['S2','S4','S7','S11','S13','S15','S21', 'Op_Setting_1', 'Op_Setting_2', 'Op_Setting_3']
NEUTRAL_BASELINES = {
    'S11': 47.05, 'S13': 2388.06, 'S15': 8.42, 
    'Op_Setting_1': 20.0, 'Op_Setting_2': 0.70, 'Op_Setting_3': 100.0
}

engine_histories = {}

@app.post("/predict")
async def predict(input_data: dict):
    engine_id = input_data.get("engine_id", "default_unit")
    
    final_readings = {}
    for f in FEATURES:
        if f in input_data:
            final_readings[f] = input_data[f]
        elif f == 'S2' and 'temp_dht' in input_data:
            final_readings[f] = input_data['temp_dht'] + 600.0
        elif f == 'S4' and 'temp_ds' in input_data:
            final_readings[f] = input_data['temp_ds'] + 524.0
        elif f == 'S7' and 'light' in input_data:
            final_readings[f] = input_data['light']
        elif f == 'S21' and 'vib_rms' in input_data:
            final_readings[f] = input_data['vib_rms'] * 20.0
        else:
            final_readings[f] = NEUTRAL_BASELINES.get(f, 0.0)

    new_row = [final_readings[f] for f in FEATURES]
    
    if engine_id not in engine_histories:
        engine_histories[engine_id] = deque([new_row] * WINDOW_SIZE, maxlen=WINDOW_SIZE)
    else:
        engine_histories[engine_id].append(new_row)

    current_window_df = pd.DataFrame(list(engine_histories[engine_id]), columns=FEATURES)
    scaled_window = scaler.transform(current_window_df)
    input_tensor = scaled_window.reshape(1, WINDOW_SIZE, len(FEATURES))

    predictions = model.predict(input_tensor, verbose=0)
    
    rul_val = float(predictions[0][0][0])
    fail_val = float(predictions[1][0][0])
    sev_val = predictions[2][0]

    return {
        "RUL_cycles": round(max(0, rul_val), 1),
        "Failure_Prob": round(fail_val, 3),
        "Status": ["Healthy", "Warning", "Critical"][np.argmax(sev_val)]
    }

@app.get("/")
def home():
    return {"message": "Predictive Maintenance API is running"}