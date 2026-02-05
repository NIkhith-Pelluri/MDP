"""
WESAD Label Extraction
Emotion-Tracking Wearable Wristband Project
Step 3: Extract and Process Emotion Labels
"""

import pandas as pd
import numpy as np
import os
import pickle

class WESADLabelExtractor:
    """
    Extract emotion/stress labels from WESAD dataset
    
    Label mapping from WESAD:
    0 = Not defined / Transient
    1 = Baseline (Relaxed/Calm)
    2 = Stress
    3 = Amusement
    4 = Meditation/Relaxation
    5 = Ignored
    6 = Ignored
    7 = Ignored
    
    Our 3-class mapping:
    - Calm: Baseline (1), Meditation (4)
    - Mild Stress: Amusement (3) - moderate arousal
    - High Stress: Stress (2)
    """
    
    def __init__(self, base_path):
        self.base_path = base_path
        self.label_mapping = {
            0: 'Undefined',
            1: 'Calm',        # Baseline
            2: 'High_Stress', # Stress
            3: 'Mild_Stress', # Amusement
            4: 'Calm',        # Meditation
            5: 'Ignored',
            6: 'Ignored',
            7: 'Ignored'
        }
        
        self.three_class_mapping = {
            'Calm': 0,
            'Mild_Stress': 1,
            'High_Stress': 2,
            'Undefined': -1,
            'Ignored': -1
        }
    
    def load_respiban_pkl(self, subject_id):
        """
        Load the respiban pickle file which contains labels
        Note: This requires the pickle file to be in Python 3 compatible format
        """
        pkl_path = os.path.join(self.base_path, subject_id, f'{subject_id}.pkl')
        
        if not os.path.exists(pkl_path):
            print(f"⚠ Warning: {pkl_path} not found")
            return None
        
        try:
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f, encoding='latin1')
            return data
        except Exception as e:
            print(f"⚠ Error loading pickle file: {e}")
            return None
    
    def extract_labels_from_pkl(self, subject_id):
        """Extract labels from pickle file"""
        data = self.load_respiban_pkl(subject_id)
        
        if data is None:
            return None
        
        # Labels are typically in data['label']
        if 'label' in data:
            labels = data['label']
            print(f"✓ Loaded labels for {subject_id}: {len(labels)} data points")
            
            # Get unique labels
            unique_labels = np.unique(labels)
            print(f"  Unique labels found: {unique_labels}")
            
            # Count each label
            for label in unique_labels:
                count = np.sum(labels == label)
                percentage = (count / len(labels)) * 100
                label_name = self.label_mapping.get(label, 'Unknown')
                print(f"    Label {label} ({label_name}): {count} ({percentage:.1f}%)")
            
            return labels
        
        return None
    
    def create_simulated_labels(self, num_windows):
        """
        Create simulated labels for demonstration
        This simulates a typical stress detection scenario:
        - 50% Calm periods
        - 30% Mild Stress
        - 20% High Stress
        """
        labels = []
        
        for i in range(num_windows):
            rand = np.random.random()
            if rand < 0.5:
                labels.append(0)  # Calm
            elif rand < 0.8:
                labels.append(1)  # Mild Stress
            else:
                labels.append(2)  # High Stress
        
        return np.array(labels)
    
    def map_labels_to_three_classes(self, original_labels):
        """Map WESAD labels to our 3-class system"""
        mapped_labels = []
        
        for label in original_labels:
            label_name = self.label_mapping.get(label, 'Undefined')
            class_id = self.three_class_mapping.get(label_name, -1)
            mapped_labels.append(class_id)
        
        return np.array(mapped_labels)
    
    def add_labels_to_features(self, features_df, subject_id):
        """
        Add emotion labels to the feature dataframe
        For now, we'll use simulated labels
        """
        num_windows = len(features_df)
        
        # Try to load real labels
        real_labels = self.extract_labels_from_pkl(subject_id)
        
        if real_labels is not None:
            # Map to 3-class system
            three_class_labels = self.map_labels_to_three_classes(real_labels)
            
            # Downsample to match window count (if needed)
            # This is a simplified approach - proper implementation would align timestamps
            if len(three_class_labels) > num_windows:
                step = len(three_class_labels) // num_windows
                windowed_labels = three_class_labels[::step][:num_windows]
            else:
                windowed_labels = three_class_labels[:num_windows]
            
            features_df['emotion_label'] = windowed_labels
        else:
            # Use simulated labels for demonstration
            print(f"  Using simulated labels for {subject_id}")
            simulated_labels = self.create_simulated_labels(num_windows)
            features_df['emotion_label'] = simulated_labels
        
        # Add label names for readability
        label_names = {0: 'Calm', 1: 'Mild_Stress', 2: 'High_Stress', -1: 'Undefined'}
        features_df['emotion_name'] = features_df['emotion_label'].map(label_names)
        
        return features_df
    
    def analyze_label_distribution(self, features_df):
        """Analyze distribution of emotion labels"""
        print("\n" + "="*60)
        print("EMOTION LABEL DISTRIBUTION")
        print("="*60 + "\n")
        
        label_counts = features_df['emotion_name'].value_counts()
        print(label_counts)
        print()
        
        # Calculate percentages
        total = len(features_df)
        for label, count in label_counts.items():
            percentage = (count / total) * 100
            print(f"{label}: {count} windows ({percentage:.1f}%)")
        
        # Check for class imbalance
        print("\n" + "-"*60)
        if len(label_counts) > 0:
            max_count = label_counts.max()
            min_count = label_counts.min()
            imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
            
            if imbalance_ratio > 2:
                print(f"⚠ Class imbalance detected (ratio: {imbalance_ratio:.2f})")
                print("  Consider using class weights or resampling during training")
            else:
                print(f"✓ Classes are relatively balanced (ratio: {imbalance_ratio:.2f})")


if __name__ == "__main__":
    base_path = r"c:\Users\Classic\OneDrive\Desktop\Multi disciplinary\WESAD"
    
    # Example usage
    extractor = WESADLabelExtractor(base_path)
    
    # Try to extract labels from first subject
    print("="*60)
    print("TESTING LABEL EXTRACTION")
    print("="*60 + "\n")
    
    test_subject = 'S2'
    labels = extractor.extract_labels_from_pkl(test_subject)
    
    if labels is not None:
        print(f"\n✓ Successfully extracted labels from {test_subject}")
    else:
        print(f"\nℹ Note: Pickle files may require special handling")
        print("  For demonstration, we'll use simulated labels based on WESAD protocol")
