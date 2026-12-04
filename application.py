
from flask import Flask, request, jsonify, render_template

import numpy as np
import pandas as pd

from src.pipelines.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__)

app = application

# Route for home page
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'Get':
        return render_template('home.html')
    else:
        data = CustomData(
            gender=request.form.get('gender'),
            race_ethnicity=request.form.get('race_ethnicity'),
            parental_level_of_education=request.form.get('parental_level_of_education'),
            lunch=request.form.get('lunch'),
            test_preparation_course=request.form.get('test_preparation_course'),
            writing_score=float(request.form.get('writing_score')),
            reading_score=float(request.form.get('reading_score'))
        )

        pred_df = data.get_data_as_dataframe()
        print(pred_df)
        print("Before Prediction")

        predict_pipeline = PredictPipeline()
        print("middle Prediction")

        results = predict_pipeline.predict(pred_df)
        print("after Prediction")
        print(f'Predicted math score: {results[0]}')

        return render_template('home.html', results=results[0])


if __name__ == "__main__":
    host = "127.0.0.1"
    port = 5000
    print(f"Open the app: http://{host}:{port}")
    app.run(host=host, port=port)
    