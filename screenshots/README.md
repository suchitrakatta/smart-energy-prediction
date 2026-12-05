
# Smart Energy Consumption Prediction & Anomaly Detection

## Project Overview
This project uses Machine Learning to predict household electricity consumption and detect unusual energy usage patterns.

It helps users understand electricity consumption and identify abnormal usage through an interactive web application.

## Problem Statement
Electricity consumption changes over time. Identifying unusual consumption patterns and predicting future usage can help improve energy monitoring and management.

## Objectives
- Predict household electricity consumption.
- Detect unusual electricity consumption patterns.
- Visualize consumption data through graphs.
- Maintain a history of previous predictions.
- Provide an interactive web dashboard.

## Technologies Used
- Python
- Machine Learning
- Flask
- Pandas
- NumPy
- Scikit-learn
- HTML
- CSS
- Chart.js

## Machine Learning Algorithms

### 1. Random Forest Regressor
Used to predict household electricity consumption.

Model Evaluation:
- MAE: 0.3378
- RMSE: 0.4885
- R² Score: 0.5702

### 2. Isolation Forest
Used to identify unusual electricity consumption patterns.

Anomaly Detection Results:
- Total hourly records: 34,168
- Normal records: 33,484
- Detected anomalies: 684

## Project Features
- Electricity consumption prediction
- Anomaly detection
- Interactive dashboard
- Consumption visualization
- Prediction history
- Flask-based web application

## Project Structure

smart-energy-prediction/
- app.py
- train.py
- anomaly_detection.py
- check_data.py
- eda.py
- prediction_model.pkl
- anomaly_model.pkl
- anomaly_results.csv
- anomaly_detection.png
- templates/
  - index.html
  - dashboard.html
  - history.html

## How to Run the Project

1. Clone the repository:

   git clone https://github.com/suchitrakatta/smart-energy-prediction.git

2. Open the project folder:

   cd smart-energy-prediction

3. Install the required libraries:

   pip install flask pandas numpy scikit-learn joblib matplotlib

4. Run the application:

   python app.py

5. Open your browser:

   http://127.0.0.1:5000/

## Future Enhancements
- Improve prediction accuracy.
- Add real-time energy monitoring.
- Develop more advanced anomaly detection.
- Add energy consumption reports.

## Author
Suchitra

B.Tech - Computer Science and Engineering (AI & ML)
