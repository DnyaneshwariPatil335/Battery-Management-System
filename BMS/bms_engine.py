import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

"""
MODULE: BMS ENGINE (CSV-BASED) - ALERT DETECTION VERSION
DESCRIPTION: 
This module handles data ingestion and implements the "Abnormal Condition Detection" system.
It monitors temperature, SOH, and degradation velocity to trigger safety alerts.
"""

def load_ev_dataset(filepath="india_ev_bms_dataset_5000_bms_applied.csv"):
    """
    Loads the dataset and ensures column names are sanitized.
    """
    if not os.path.exists(filepath):
        print(f"Error: File {filepath} not found.")
        return pd.DataFrame()
    
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()
    
    required = ['battery_temperature', 'state_of_charge', 'charge_cycles']
    if any(col not in df.columns for col in required):
        return pd.DataFrame()

    # Derived Engineering Metrics
    temp_stress = (df['battery_temperature'] - 30).clip(0) * 0.15
    cycle_wear = df['charge_cycles'] * 0.012
    df['soh_pct'] = (100 - (cycle_wear + temp_stress)).clip(65, 100).round(2)
    
    df['range_degradation_pct'] = (100 - df['soh_pct']) * 1.12
    df['vehicle_id'] = [f'EV-{2025000+i}' for i in range(len(df))]
    
    return df

def preprocess_and_engineer_features(df):
    """
    Transforms raw CSV data into engineering features and detects abnormalities.
    """
    if df.empty: return df
    
    # 1. Cleaning
    df = df.dropna(subset=['battery_temperature', 'state_of_charge', 'charge_cycles'])
    
    # 2. Engineering
    df['power_kw'] = (df['battery_pack_voltage'] * df['battery_current']) / 1000
    df['health_loss_index'] = (100 - df['soh_pct']) / df['charge_cycles'].replace(0, 1)
    
    # 3. DETECTION LOGIC: Abnormal Conditions
    df['alerts'] = [[] for _ in range(len(df))]
    
    for idx, row in df.iterrows():
        # High Temperature Check (>48C)
        if row['battery_temperature'] > 48:
            df.at[idx, 'alerts'].append("HIGH_TEMPERATURE_CRITICAL")
        
        # Excessive Degradation Check (SOH < 80%)
        if row['soh_pct'] < 80:
            df.at[idx, 'alerts'].append("EXCESSIVE_DEGRADATION")
            
        # Rapid SOH Drop (Based on health loss velocity per cycle)
        if row['health_loss_index'] > 0.05:
            df.at[idx, 'alerts'].append("RAPID_SOH_DROP_DETECTED")

    # 4. Normalization for ML
    scaler = MinMaxScaler()
    cols_to_norm = ['battery_pack_voltage', 'battery_current', 'battery_temperature', 'charge_cycles']
    df[[f'norm_{c}' for c in cols_to_norm]] = scaler.fit_transform(df[cols_to_norm])
    
    return df

def calculate_performance_scores(df):
    """
    Scoring Model: Penalizes units with active abnormality alerts.
    """
    if df.empty: return df
    
    norm_soh = df['soh_pct'] / 100
    norm_thermal = 1 - (df['battery_temperature'] / 70).clip(0, 1)
    norm_cycle = 1 - (df['charge_cycles'] / df['charge_cycles'].max())
    
    # Base Score
    df['performance_score'] = ((norm_soh * 40) + (norm_thermal * 30) + (norm_cycle * 30)) * 100
    
    # Penalty for alerts
    df['performance_score'] = df.apply(lambda x: x['performance_score'] - (len(x['alerts']) * 15), axis=1)
    df['performance_score'] = df['performance_score'].round(2)
    
    return df.sort_values(by='performance_score', ascending=False).reset_index(drop=True)

if __name__ == "__main__":
    test_df = load_ev_dataset()
    if not test_df.empty:
        processed = preprocess_and_engineer_features(test_df)
        print("Alert Detection Logic Initialized.")