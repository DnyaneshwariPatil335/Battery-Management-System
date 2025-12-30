from flask import Flask, jsonify, request, render_template
import pandas as pd
import numpy as np
from bms_engine import load_ev_dataset, preprocess_and_engineer_features, calculate_performance_scores
from bms_analytics import BMSAnalytics

app = Flask(__name__)

# Initialize Analytics Engine
analytics = BMSAnalytics()
dataset_path = "india_ev_bms_dataset_5000_bms_applied.csv"
ai_insights = analytics.train(filepath=dataset_path)

# Process Full Dataset with Alert Detection
raw_fleet = load_ev_dataset(dataset_path)
processed_fleet = preprocess_and_engineer_features(raw_fleet)
fleet_data = calculate_performance_scores(processed_fleet)

@app.route('/favicon.ico')
def favicon():
    return '', 204

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/api/fleet/vehicles', methods=['GET'])
def get_all_vehicles():
    return jsonify(fleet_data[['vehicle_id', 'vehicle_name']].to_dict(orient='records'))

@app.route('/api/vehicle/<vehicle_id>', methods=['GET'])
def get_vehicle_details(vehicle_id):
    vehicle_row = fleet_data[fleet_data['vehicle_id'] == vehicle_id]
    if vehicle_row.empty:
        return jsonify({"error": "Vehicle not found"}), 404
    
    top_5 = fleet_data.head(5)
    comparative_ai_analysis = analytics.generate_comparative_analysis(top_5)
    
    benchmarks = {
        "avg_soh": round(top_5['soh_pct'].mean(), 2),
        "avg_temp": round(top_5['battery_temperature'].mean(), 2),
        "top_5_ai_analysis": comparative_ai_analysis
    }
    
    # ML Prediction
    df_encoded = pd.get_dummies(fleet_data, columns=['vehicle_name'])
    vehicle_idx = vehicle_row.index[0]
    available_features = [f for f in analytics.feature_names if f in df_encoded.columns]
    features_only = df_encoded[available_features].iloc[[vehicle_idx]]
    prediction = analytics.predict_health(features_only)
    
    details = clean_data(vehicle_row.iloc[0].to_dict())
    
    # Include Alerts in Response
    return jsonify({
        "details": details,
        "benchmarks": benchmarks,
        "ml_predictions": prediction,
        "active_alerts": details.get('alerts', [])
    })

@app.route('/api/fleet/analytics', methods=['GET'])
def get_fleet_analytics():
    rankings = fleet_data[['vehicle_id', 'vehicle_name', 'performance_score', 'soh_pct', 'battery_temperature', 'alerts']].head(15).to_dict(orient='records')
    best_v = fleet_data.iloc[0].to_dict()
    worst_v = fleet_data.iloc[-1].to_dict()

    return jsonify({
        "status": "success",
        "dataset_count": len(fleet_data),
        "performance_rankings": rankings,
        "summary": {
            "best_performing_ev": clean_data(best_v),
            "worst_performing_ev": clean_data(worst_v)
        },
        "ai_analysis_report": ai_insights
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    df_encoded = pd.get_dummies(fleet_data, columns=['vehicle_name'])
    sample_index = np.random.randint(0, len(fleet_data))
    available_features = [f for f in analytics.feature_names if f in df_encoded.columns]
    features_only = df_encoded[available_features].iloc[[sample_index]]
    prediction = analytics.predict_health(features_only)
    vehicle_info = fleet_data.iloc[sample_index].to_dict()
    
    return jsonify({
        "vehicle_id": vehicle_info['vehicle_id'],
        "vehicle_model": vehicle_info['vehicle_name'],
        "current_state": clean_data(vehicle_info),
        "ml_predictions": prediction
    })

def clean_data(d):
    return {k: (v if not isinstance(v, (np.generic, float)) or not np.isnan(v) else None) for k, v in d.items()}

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True, use_reloader=False)