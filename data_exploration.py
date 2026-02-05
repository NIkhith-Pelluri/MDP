"""
WESAD Dataset Exploration
Emotion-Tracking Wearable Wristband Project
Step 1: Data Loading and Initial Analysis
"""

import pandas as pd
import numpy as np
import os
import glob
from datetime import datetime

class WESADExplorer:
    def __init__(self, base_path):
        self.base_path = base_path
        self.subjects = []
        self.data_summary = {}
        
    def discover_subjects(self):
        """Discover all available subject folders"""
        subject_folders = glob.glob(os.path.join(self.base_path, 'S*'))
        self.subjects = [os.path.basename(folder) for folder in subject_folders if os.path.isdir(folder)]
        self.subjects.sort()
        print(f"✓ Found {len(self.subjects)} subjects: {', '.join(self.subjects)}")
        return self.subjects
    
    def read_sensor_data(self, subject_id, sensor_type):
        """
        Read sensor data for a specific subject
        sensor_type: 'HR', 'TEMP', 'ACC', 'BVP', 'EDA', 'IBI'
        """
        file_path = os.path.join(self.base_path, subject_id, f'{subject_id}_E4_Data', f'{sensor_type}.csv')
        
        if not os.path.exists(file_path):
            print(f"⚠ Warning: {file_path} not found")
            return None
        
        # Read the CSV file
        data = pd.read_csv(file_path, header=None)
        
        # First row is timestamp, second is sampling rate (for most sensors)
        if sensor_type in ['HR', 'TEMP', 'EDA', 'BVP']:
            start_time = data.iloc[0, 0]
            sampling_rate = data.iloc[1, 0]
            sensor_values = data.iloc[2:, 0].values
        elif sensor_type == 'ACC':
            start_time = data.iloc[0, 0]
            sampling_rate = data.iloc[1, 0]
            sensor_values = data.iloc[2:, :].values  # 3-axis accelerometer
        elif sensor_type == 'IBI':
            # IBI has different format
            start_time = data.iloc[0, 0]
            sensor_values = data.iloc[1:, :].values
            sampling_rate = None
        
        return {
            'start_time': start_time,
            'sampling_rate': sampling_rate,
            'values': sensor_values,
            'length': len(sensor_values)
        }
    
    def read_info_file(self, subject_id):
        """Read info.txt to get device metadata"""
        info_path = os.path.join(self.base_path, subject_id, f'{subject_id}_E4_Data', 'info.txt')
        
        if not os.path.exists(info_path):
            return None
        
        with open(info_path, 'r') as f:
            info = f.read()
        
        return info
    
    def analyze_subject(self, subject_id):
        """Comprehensive analysis of a single subject"""
        print(f"\n{'='*60}")
        print(f"Analyzing Subject: {subject_id}")
        print(f"{'='*60}")
        
        analysis = {
            'subject_id': subject_id,
            'sensors': {}
        }
        
        # Analyze each sensor
        sensors = ['HR', 'TEMP', 'ACC', 'BVP', 'EDA']
        
        for sensor in sensors:
            data = self.read_sensor_data(subject_id, sensor)
            if data:
                if sensor == 'ACC':
                    values = data['values']
                    print(f"\n{sensor} (3-axis):")
                    print(f"  Sampling Rate: {data['sampling_rate']} Hz")
                    print(f"  Data Points: {data['length']}")
                    print(f"  Duration: {data['length'] / data['sampling_rate']:.2f} seconds")
                    print(f"  X-axis range: [{values[:, 0].min():.2f}, {values[:, 0].max():.2f}]")
                    print(f"  Y-axis range: [{values[:, 1].min():.2f}, {values[:, 1].max():.2f}]")
                    print(f"  Z-axis range: [{values[:, 2].min():.2f}, {values[:, 2].max():.2f}]")
                    
                    analysis['sensors'][sensor] = {
                        'sampling_rate': data['sampling_rate'],
                        'data_points': data['length'],
                        'duration': data['length'] / data['sampling_rate'],
                        'x_range': [float(values[:, 0].min()), float(values[:, 0].max())],
                        'y_range': [float(values[:, 1].min()), float(values[:, 1].max())],
                        'z_range': [float(values[:, 2].min()), float(values[:, 2].max())]
                    }
                else:
                    values = data['values']
                    print(f"\n{sensor}:")
                    print(f"  Sampling Rate: {data['sampling_rate']} Hz")
                    print(f"  Data Points: {data['length']}")
                    print(f"  Duration: {data['length'] / data['sampling_rate']:.2f} seconds")
                    print(f"  Mean: {values.mean():.2f}")
                    print(f"  Std Dev: {values.std():.2f}")
                    print(f"  Min: {values.min():.2f}")
                    print(f"  Max: {values.max():.2f}")
                    
                    analysis['sensors'][sensor] = {
                        'sampling_rate': data['sampling_rate'],
                        'data_points': data['length'],
                        'duration': data['length'] / data['sampling_rate'],
                        'mean': float(values.mean()),
                        'std': float(values.std()),
                        'min': float(values.min()),
                        'max': float(values.max())
                    }
        
        self.data_summary[subject_id] = analysis
        return analysis
    
    def analyze_all_subjects(self):
        """Analyze all subjects in the dataset"""
        print("\n" + "="*60)
        print("WESAD DATASET ANALYSIS")
        print("="*60)
        
        for subject in self.subjects:
            self.analyze_subject(subject)
        
        print("\n" + "="*60)
        print("SUMMARY STATISTICS ACROSS ALL SUBJECTS")
        print("="*60)
        
        self._print_summary()
    
    def _print_summary(self):
        """Print summary statistics across all subjects"""
        sensors = ['HR', 'TEMP', 'ACC', 'BVP', 'EDA']
        
        for sensor in sensors:
            print(f"\n{sensor} Summary:")
            
            if sensor == 'ACC':
                continue  # Skip detailed summary for ACC
            
            means = []
            sampling_rates = []
            durations = []
            
            for subject_id, data in self.data_summary.items():
                if sensor in data['sensors']:
                    sensor_data = data['sensors'][sensor]
                    means.append(sensor_data['mean'])
                    sampling_rates.append(sensor_data['sampling_rate'])
                    durations.append(sensor_data['duration'])
            
            if means:
                print(f"  Average Mean across subjects: {np.mean(means):.2f}")
                print(f"  Std Dev of means: {np.std(means):.2f}")
                print(f"  Common Sampling Rate: {sampling_rates[0]} Hz")
                print(f"  Average Duration: {np.mean(durations):.2f} seconds")
    
    def export_summary_to_csv(self, output_file='wesad_summary.csv'):
        """Export summary statistics to CSV"""
        rows = []
        
        for subject_id, data in self.data_summary.items():
            for sensor, sensor_data in data['sensors'].items():
                row = {
                    'Subject': subject_id,
                    'Sensor': sensor,
                    'Sampling_Rate': sensor_data.get('sampling_rate', 'N/A'),
                    'Data_Points': sensor_data.get('data_points', 'N/A'),
                    'Duration_Seconds': sensor_data.get('duration', 'N/A'),
                }
                
                if sensor != 'ACC':
                    row.update({
                        'Mean': sensor_data.get('mean', 'N/A'),
                        'Std_Dev': sensor_data.get('std', 'N/A'),
                        'Min': sensor_data.get('min', 'N/A'),
                        'Max': sensor_data.get('max', 'N/A')
                    })
                
                rows.append(row)
        
        df = pd.DataFrame(rows)
        output_path = os.path.join(self.base_path, output_file)
        df.to_csv(output_path, index=False)
        print(f"\n✓ Summary exported to: {output_path}")


if __name__ == "__main__":
    # Initialize explorer
    base_path = r"c:\Users\Classic\OneDrive\Desktop\Multi disciplinary\WESAD"
    explorer = WESADExplorer(base_path)
    
    # Discover subjects
    explorer.discover_subjects()
    
    # Analyze first subject as example
    if explorer.subjects:
        print("\n" + "="*60)
        print("DETAILED ANALYSIS OF FIRST SUBJECT")
        print("="*60)
        explorer.analyze_subject(explorer.subjects[0])
        
        print("\n" + "="*60)
        print("Would you like to analyze all subjects? (This may take a moment)")
        print("="*60)
