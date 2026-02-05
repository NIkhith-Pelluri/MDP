"""
WESAD Dataset Preprocessing
Emotion-Tracking Wearable Wristband Project
Step 2: Data Preprocessing and Feature Engineering
"""

import pandas as pd
import numpy as np
import os
from scipy import signal
from scipy.stats import skew, kurtosis

class WESADPreprocessor:
    def __init__(self, base_path):
        self.base_path = base_path
        self.window_size = 60  # 60 second windows
        
    def load_sensor_data(self, subject_id, sensor_type):
        """Load sensor data and return as numpy array with timestamps"""
        file_path = os.path.join(self.base_path, subject_id, f'{subject_id}_E4_Data', f'{sensor_type}.csv')
        
        if not os.path.exists(file_path):
            return None, None, None
        
        data = pd.read_csv(file_path, header=None)
        
        if sensor_type in ['HR', 'TEMP', 'EDA', 'BVP']:
            start_time = data.iloc[0, 0]
            sampling_rate = data.iloc[1, 0]
            values = data.iloc[2:, 0].values.astype(float)
        elif sensor_type == 'ACC':
            start_time = data.iloc[0, 0]
            sampling_rate = data.iloc[1, 0]
            values = data.iloc[2:, :].values.astype(float)
        
        # Create timestamps
        timestamps = start_time + np.arange(len(values)) / sampling_rate
        
        return values, timestamps, sampling_rate
    
    def compute_hr_features(self, hr_data, window_indices):
        """
        Compute Heart Rate features for emotion detection
        Features: Mean HR, HR variability, RMSSD, min, max, range
        """
        if len(hr_data) == 0:
            return {}
        
        # Remove invalid readings (typically 0 or outliers)
        valid_hr = hr_data[(hr_data > 40) & (hr_data < 200)]
        
        if len(valid_hr) == 0:
            return {}
        
        features = {
            'hr_mean': np.mean(valid_hr),
            'hr_std': np.std(valid_hr),
            'hr_min': np.min(valid_hr),
            'hr_max': np.max(valid_hr),
            'hr_range': np.max(valid_hr) - np.min(valid_hr),
        }
        
        # Heart Rate Variability (RMSSD - Root Mean Square of Successive Differences)
        if len(valid_hr) > 1:
            hr_diffs = np.diff(valid_hr)
            rmssd = np.sqrt(np.mean(hr_diffs ** 2))
            features['hr_rmssd'] = rmssd
            features['hr_diff_mean'] = np.mean(np.abs(hr_diffs))
        
        return features
    
    def compute_temp_features(self, temp_data):
        """
        Compute Temperature features
        Features: Mean temp, std, rate of change
        """
        if len(temp_data) == 0:
            return {}
        
        features = {
            'temp_mean': np.mean(temp_data),
            'temp_std': np.std(temp_data),
            'temp_min': np.min(temp_data),
            'temp_max': np.max(temp_data),
            'temp_range': np.max(temp_data) - np.min(temp_data),
        }
        
        # Temperature change rate
        if len(temp_data) > 1:
            temp_diff = np.diff(temp_data)
            features['temp_change_rate'] = np.mean(np.abs(temp_diff))
            features['temp_slope'] = (temp_data[-1] - temp_data[0]) / len(temp_data)
        
        return features
    
    def compute_acc_features(self, acc_data):
        """
        Compute Accelerometer features (motion/activity)
        Features: Movement magnitude, energy, variance
        """
        if len(acc_data) == 0 or acc_data.shape[1] != 3:
            return {}
        
        # Calculate magnitude of acceleration vector
        magnitude = np.sqrt(np.sum(acc_data ** 2, axis=1))
        
        features = {
            'acc_magnitude_mean': np.mean(magnitude),
            'acc_magnitude_std': np.std(magnitude),
            'acc_magnitude_max': np.max(magnitude),
            'acc_magnitude_min': np.min(magnitude),
        }
        
        # Activity level indicators
        features['acc_energy'] = np.sum(magnitude ** 2)
        features['acc_x_std'] = np.std(acc_data[:, 0])
        features['acc_y_std'] = np.std(acc_data[:, 1])
        features['acc_z_std'] = np.std(acc_data[:, 2])
        
        # Movement intensity
        features['acc_movement_intensity'] = np.mean(np.abs(magnitude - np.mean(magnitude)))
        
        return features
    
    def compute_eda_features(self, eda_data):
        """
        Compute EDA (Electrodermal Activity) features
        EDA is highly correlated with stress and arousal
        """
        if len(eda_data) == 0:
            return {}
        
        features = {
            'eda_mean': np.mean(eda_data),
            'eda_std': np.std(eda_data),
            'eda_min': np.min(eda_data),
            'eda_max': np.max(eda_data),
            'eda_range': np.max(eda_data) - np.min(eda_data),
        }
        
        # EDA response characteristics
        if len(eda_data) > 1:
            eda_diff = np.diff(eda_data)
            features['eda_num_peaks'] = len(signal.find_peaks(eda_data)[0])
            features['eda_slope'] = (eda_data[-1] - eda_data[0]) / len(eda_data)
        
        return features
    
    def create_windowed_features(self, subject_id, window_size=60):
        """
        Create time-windowed features for a subject
        window_size: in seconds
        """
        print(f"Processing subject {subject_id}...")
        
        # Load all sensor data
        hr_data, hr_times, hr_sr = self.load_sensor_data(subject_id, 'HR')
        temp_data, temp_times, temp_sr = self.load_sensor_data(subject_id, 'TEMP')
        acc_data, acc_times, acc_sr = self.load_sensor_data(subject_id, 'ACC')
        eda_data, eda_times, eda_sr = self.load_sensor_data(subject_id, 'EDA')
        
        if hr_data is None:
            print(f"  ⚠ Warning: No HR data found for {subject_id}")
            return None
        
        # Determine overall time range
        start_time = hr_times[0]
        end_time = hr_times[-1]
        duration = end_time - start_time
        
        # Create windows
        num_windows = int(duration / window_size)
        feature_list = []
        
        for i in range(num_windows):
            window_start = start_time + i * window_size
            window_end = window_start + window_size
            
            features = {
                'subject_id': subject_id,
                'window_id': i,
                'window_start': window_start,
                'window_end': window_end
            }
            
            # Extract HR data for this window
            if hr_data is not None:
                hr_mask = (hr_times >= window_start) & (hr_times < window_end)
                hr_window = hr_data[hr_mask]
                features.update(self.compute_hr_features(hr_window, hr_mask))
            
            # Extract Temp data for this window
            if temp_data is not None:
                temp_mask = (temp_times >= window_start) & (temp_times < window_end)
                temp_window = temp_data[temp_mask]
                features.update(self.compute_temp_features(temp_window))
            
            # Extract ACC data for this window
            if acc_data is not None:
                acc_mask = (acc_times >= window_start) & (acc_times < window_end)
                acc_window = acc_data[acc_mask]
                features.update(self.compute_acc_features(acc_window))
            
            # Extract EDA data for this window
            if eda_data is not None:
                eda_mask = (eda_times >= window_start) & (eda_times < window_end)
                eda_window = eda_data[eda_mask]
                features.update(self.compute_eda_features(eda_window))
            
            feature_list.append(features)
        
        print(f"  ✓ Created {len(feature_list)} feature windows")
        return pd.DataFrame(feature_list)
    
    def process_all_subjects(self, subject_list, output_file='wesad_features.csv'):
        """Process all subjects and combine features"""
        all_features = []
        
        print("\n" + "="*60)
        print("FEATURE EXTRACTION FROM WESAD DATASET")
        print("="*60 + "\n")
        
        for subject_id in subject_list:
            features_df = self.create_windowed_features(subject_id, self.window_size)
            if features_df is not None:
                all_features.append(features_df)
        
        if all_features:
            combined_df = pd.concat(all_features, ignore_index=True)
            
            # Save to CSV
            output_path = os.path.join(self.base_path, output_file)
            combined_df.to_csv(output_path, index=False)
            
            print("\n" + "="*60)
            print(f"✓ Feature extraction complete!")
            print(f"✓ Total windows: {len(combined_df)}")
            print(f"✓ Total features: {len(combined_df.columns)}")
            print(f"✓ Output saved to: {output_path}")
            print("="*60)
            
            return combined_df
        
        return None
    
    def get_feature_statistics(self, features_df):
        """Get statistics of extracted features"""
        print("\n" + "="*60)
        print("FEATURE STATISTICS")
        print("="*60 + "\n")
        
        # Select only numeric columns
        numeric_cols = features_df.select_dtypes(include=[np.number]).columns
        
        stats = features_df[numeric_cols].describe()
        print(stats)
        
        # Check for missing values
        missing = features_df.isnull().sum()
        missing = missing[missing > 0]
        
        if len(missing) > 0:
            print("\n⚠ Missing values detected:")
            print(missing)
        else:
            print("\n✓ No missing values detected")
        
        return stats


if __name__ == "__main__":
    # Initialize preprocessor
    base_path = r"c:\Users\Classic\OneDrive\Desktop\Multi disciplinary\WESAD"
    preprocessor = WESADPreprocessor(base_path)
    
    # Example: Process first 3 subjects
    subjects = ['S2', 'S3', 'S4']
    
    print("Starting feature extraction for subjects:", subjects)
    print("This may take a few minutes...\n")
    
    # Process subjects
    features_df = preprocessor.process_all_subjects(subjects)
    
    if features_df is not None:
        # Show feature statistics
        preprocessor.get_feature_statistics(features_df)
        
        # Display first few rows
        print("\n" + "="*60)
        print("SAMPLE FEATURES (First 5 windows)")
        print("="*60)
        print(features_df.head())
