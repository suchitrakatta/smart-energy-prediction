
from flask import Flask, render_template, request
import joblib
import pandas as pd
from datetime import datetime
import os
import json

app = Flask(__name__)
import json

@app.route("/dashboard")
def dashboard():

    data = pd.read_csv("anomaly_results.csv")

    total_records = len(data)
    normal_records = (data["status"] == "Normal").sum()
    anomaly_records = (data["status"] == "Anomaly").sum()
    graph_data = data.tail(1000)

    dates = graph_data["datetime"].tolist()
    consumption = graph_data["consumption"].tolist()
    anomaly_points = graph_data["consumption"].where(
    graph_data["anomaly"] == -1
).tolist()

    return render_template(
    "dashboard.html",
    total_records=total_records,
    normal_records=normal_records,
    anomaly_records=anomaly_records,
    dates=dates,
    consumption=consumption,
    anomaly_points=anomaly_points,
)

# Load trained models
model = joblib.load("prediction_model.pkl")
anomaly_model = joblib.load("anomaly_model.pkl")

@app.route("/history")
def prediction_history():

    if os.path.exists("prediction_history.csv"):
        history_data = pd.read_csv("prediction_history.csv")
        history = history_data.to_dict(orient="records")
    else:
        history = []

    return render_template(
        "history.html",
        history=history
    )


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    status = None

    if request.method == "POST":

        hour = int(request.form["hour"])
        day = int(request.form["day"])
        month = int(request.form["month"])
        day_of_week = int(request.form["day_of_week"])

        lag_1 = float(request.form["lag_1"])
        lag_24 = float(request.form["lag_24"])
        rolling_mean_24 = float(request.form["rolling_mean_24"])

        input_data = pd.DataFrame([[
            hour,
            day,
            month,
            day_of_week,
            lag_1,
            lag_24,
            rolling_mean_24
        ]], columns=[
            "hour",
            "day",
            "month",
            "day_of_week",
            "lag_1",
            "lag_24",
            "rolling_mean_24"
        ])

        # Predict electricity consumption
        prediction = round(
            model.predict(input_data)[0], 3
        )

        # Detect anomaly
        anomaly_result = anomaly_model.predict(
            pd.DataFrame({"consumption": [prediction]})
        )[0]

        if anomaly_result == -1:
            status = "Unusual Consumption"
        else:
            status = "Normal Consumption"
        history = pd.DataFrame([{
            "date_time": datetime.now(),
            "hour": hour,
            "day": day,
            "month": month,
            "predicted_consumption": prediction,
            "status": status
        }])

        file_exists = os.path.isfile("prediction_history.csv")

        history.to_csv(
            "prediction_history.csv",
            mode="a",
            header=not file_exists,
            index=False
        )

        print("Prediction history saved!")

    return render_template(
        "index.html",
        prediction=prediction,
        status=status
    )


if __name__ == "__main__":
    app.run(debug=True)
