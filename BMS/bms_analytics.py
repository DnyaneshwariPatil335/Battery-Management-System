import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from bms_engine import load_ev_dataset, preprocess_and_engineer_features

"""
MODULE: BMS ANALYTICS
DESCRIPTION:
Uses Random Forest Regression to predict SOH and Remaining Useful Life (RUL).
Optimized for the Indian EV dataset parameters.

FIX: 
1. Added .select_dtypes(include=[np.number]) to ensure 'alerts' (list) 
   and other non-numeric columns are excluded from ML training features.
2. Fixed circular import in the __main__ block for standalone testing.
"""

class BMSAnalytics:
    def __init__(self):
        self.soh_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.rul_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.is_trained = False
        self.feature_names = []

    def prepare_data(self, df):
        # Strip categorical columns specifically
        if 'vehicle_name' in df.columns:
            df['vehicle_name'] = df['vehicle_name'].str.strip()
            df_encoded = pd.get_dummies(df, columns=['vehicle_name'], drop_first=False)
        else:
            df_encoded = df.copy()
        
        # Calculate Target: RUL (Cycles until 70% SOH)
        df_encoded['target_rul'] = ((df_encoded['soh_pct'] - 70) / 
                                   (df_encoded['health_loss_index'].replace(0, 0.0001))).clip(0, 5000)
        
        # Define features to exclude (targets and non-numeric metadata)
        excluded = ['timestamp', 'vehicle_id', 'fault_type', 'risk_level', 'recommended_action',
                    'bms_fault_detected', 'bms_risk_level', 'bms_recommended_action',
                    'soh_pct', 'target_rul', 'performance_score', 'range_degradation_pct', 
                    'health_loss_index', 'alerts']
        
        # Filter for features not in excluded list
        cols = [col for col in df_encoded.columns if col not in excluded]
        
        # STRENGTHENED FIX: Force selection of numeric types only to prevent 
        # "ValueError: setting an array element with a sequence" (caused by 'alerts' list)
        X = df_encoded[cols].select_dtypes(include=[np.number])
        self.feature_names = X.columns.tolist()
        
        y_soh = df_encoded['soh_pct']
        y_rul = df_encoded['target_rul']
        
        return X, y_soh, y_rul

    def train(self, filepath="india_ev_bms_dataset_5000_bms_applied.csv"):
        print(f"BMS AI: Training on dataset {filepath}...")
        raw_df = load_ev_dataset(filepath)
        if raw_df.empty:
            return {"error": "Dataset ingestion failed. Check CSV file path and headers."}
            
        processed_df = preprocess_and_engineer_features(raw_df)
        X, y_soh, y_rul = self.prepare_data(processed_df)
        
        if X.empty:
            print("Error: No numeric features found for training.")
            return {"error": "Training failed: No valid features."}

        # ML Training
        X_train, X_test, y_train, y_test = train_test_split(X, y_soh, test_size=0.2, random_state=42)
        self.soh_model.fit(X_train, y_train)
        
        X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X, y_rul, test_size=0.2, random_state=42)
        self.rul_model.fit(X_train_r, y_train_r)
        
        self.is_trained = True
        return self.get_insights()

    def generate_comparative_analysis(self, top_5_df):
        """
        AI Logic: Evaluates why the top 5 batteries are outperforming the rest.
        Provides strengths and weaknesses for each industry leader.
        """
        comparative_report = []
        
        # Global reason for outperformance
        avg_temp_top_5 = top_5_df['battery_temperature'].mean()
        avg_cycles_top_5 = top_5_df['charge_cycles'].mean()
        
        summary = f"The Top 5 performers outperform the fleet primarily due to superior thermal stability (Avg {avg_temp_top_5:.1f}°C) and efficient cycle management (Avg {avg_cycles_top_5:.0f} cycles)."

        for _, row in top_5_df.iterrows():
            # Heuristic Analysis per unit
            strength = "High Thermal Resilience" if row['battery_temperature'] < 32 else "High Cycle Efficiency"
            weakness = "Current Sensitivity" if row['battery_current'] > 45 else "Voltage Stability at Low SoC"
            
            # Why it outperforms
            outperformance_logic = f"Maintains {row['soh_pct']}% SOH despite operational stress, outperforming others by {round(row['performance_score'] - 80, 1)}% in core reliability."

            comparative_report.append({
                "vehicle_id": row['vehicle_id'],
                "vehicle_name": row['vehicle_name'],
                "outperforms_because": outperformance_logic,
                "strength": strength,
                "weakness": weakness,
                "performance_score": row['performance_score']
            })
            
        return {
            "global_summary": summary,
            "detailed_comparisons": comparative_report
        }

    def get_insights(self):
        if not self.is_trained: return {}
        
        importances = self.soh_model.feature_importances_
        feat_imp = sorted(zip(self.feature_names, importances), key=lambda x: x[1], reverse=True)
        
        return {
            "top_degradation_factors": [
                {"factor": f[0].replace('_', ' '), "impact": round(f[1], 4)} for f in feat_imp[:3]
            ],
            "ai_executive_summary": "Degradation analysis suggests that battery temperature cycles are the primary health drivers in tropical climates.",
            "engineering_roadmap": [
                {
                    "category": "Thermal Management",
                    "strategy": "Phase Change Material Integration",
                    "description": "Utilize PCMs to buffer temperature spikes during high-current discharging."
                },
                {
                    "category": "Charging Logic",
                    "strategy": "Adaptive C-rate Throttling",
                    "description": "Dynamically reduce charging current as internal resistance increases with SOH decay."
                },
                {
                    "category": "Design Strategy",
                    "strategy": "Cell-to-Pack (CTP) Cooling",
                    "description": "Implement direct-contact liquid cooling to minimize cell-to-cell temperature gradients."
                }
            ]
        }

    def predict_health(self, input_features):
        if not self.is_trained: return None
        # Align input features with training features to prevent mismatches
        aligned_features = input_features[self.feature_names]
        return {
            "predicted_soh_pct": round(self.soh_model.predict(aligned_features)[0], 2),
            "estimated_remaining_cycles": int(self.rul_model.predict(aligned_features)[0])
        }

if __name__ == "__main__":
    # Standard testing block
    # FIXED: Direct instantiation to avoid circular import errors
    analytics = BMSAnalytics()
    analytics.train()