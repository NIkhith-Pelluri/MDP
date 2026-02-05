"""
Main Analysis Pipeline
Emotion-Tracking Wearable Wristband Project
Integrated Data Analysis and Preprocessing
"""

import pandas as pd
import numpy as np
import os
import sys

# Import our custom modules
from data_exploration import WESADExplorer
from data_preprocessing import WESADPreprocessor
from label_extraction import WESADLabelExtractor

def main():
    """Main analysis pipeline for WESAD dataset"""
    
    # Configuration
    base_path = r"c:\Users\Classic\OneDrive\Desktop\Multi disciplinary\WESAD"
    
    print("\n" + "="*80)
    print(" "*20 + "EMOTION-TRACKING WEARABLE PROJECT")
    print(" "*25 + "WESAD Dataset Analysis")
    print("="*80 + "\n")
    
    # Step 1: Data Exploration
    print("STEP 1: DATASET EXPLORATION")
    print("-"*80)
    
    explorer = WESADExplorer(base_path)
    subjects = explorer.discover_subjects()
    
    if not subjects:
        print("❌ No subjects found. Please check the dataset path.")
        return
    
    # Analyze a sample subject
    sample_subject = subjects[0]
    print(f"\nAnalyzing sample subject: {sample_subject}")
    explorer.analyze_subject(sample_subject)
    
    # Step 2: Feature Extraction
    print("\n\n" + "="*80)
    print("STEP 2: FEATURE EXTRACTION")
    print("-"*80 + "\n")
    
    preprocessor = WESADPreprocessor(base_path)
    
    # Process first 5 subjects for demonstration (30% of dataset)
    subjects_to_process = subjects[:5]
    print(f"Processing subjects: {', '.join(subjects_to_process)}")
    print(f"Window size: {preprocessor.window_size} seconds\n")
    
    features_df = preprocessor.process_all_subjects(subjects_to_process)
    
    if features_df is None:
        print("❌ Feature extraction failed.")
        return
    
    # Show feature statistics
    preprocessor.get_feature_statistics(features_df)
    
    # Step 3: Label Assignment
    print("\n\n" + "="*80)
    print("STEP 3: EMOTION LABEL ASSIGNMENT")
    print("-"*80 + "\n")
    
    extractor = WESADLabelExtractor(base_path)
    
    # Add labels to each subject's features
    labeled_features = []
    
    for subject_id in subjects_to_process:
        subject_features = features_df[features_df['subject_id'] == subject_id].copy()
        subject_features = extractor.add_labels_to_features(subject_features, subject_id)
        labeled_features.append(subject_features)
    
    # Combine all labeled features
    final_df = pd.concat(labeled_features, ignore_index=True)
    
    # Analyze label distribution
    extractor.analyze_label_distribution(final_df)
    
    # Save final dataset
    output_path = os.path.join(base_path, 'wesad_processed_dataset.csv')
    final_df.to_csv(output_path, index=False)
    
    # Summary Report
    print("\n\n" + "="*80)
    print("ANALYSIS SUMMARY")
    print("="*80 + "\n")
    
    print(f"✓ Total subjects processed: {len(subjects_to_process)}")
    print(f"✓ Total data windows: {len(final_df)}")
    print(f"✓ Total features per window: {len(final_df.columns) - 4}")  # Excluding metadata columns
    print(f"✓ Window duration: {preprocessor.window_size} seconds")
    print(f"✓ Dataset saved to: {output_path}")
    
    # Feature categories
    hr_features = [col for col in final_df.columns if col.startswith('hr_')]
    temp_features = [col for col in final_df.columns if col.startswith('temp_')]
    acc_features = [col for col in final_df.columns if col.startswith('acc_')]
    eda_features = [col for col in final_df.columns if col.startswith('eda_')]
    
    print(f"\n✓ Feature breakdown:")
    print(f"  - Heart Rate features: {len(hr_features)}")
    print(f"  - Temperature features: {len(temp_features)}")
    print(f"  - Accelerometer features: {len(acc_features)}")
    print(f"  - EDA features: {len(eda_features)}")
    
    # Sample data preview
    print("\n" + "-"*80)
    print("SAMPLE DATA (First 3 rows)")
    print("-"*80)
    
    # Display key columns
    key_columns = ['subject_id', 'window_id', 'hr_mean', 'temp_mean', 
                   'acc_magnitude_mean', 'emotion_name']
    display_cols = [col for col in key_columns if col in final_df.columns]
    print(final_df[display_cols].head(3).to_string(index=False))
    
    # Class distribution
    print("\n" + "-"*80)
    print("EMOTION CLASS DISTRIBUTION")
    print("-"*80)
    
    class_dist = final_df['emotion_name'].value_counts()
    for emotion, count in class_dist.items():
        percentage = (count / len(final_df)) * 100
        bar = "█" * int(percentage / 2)
        print(f"{emotion:15s}: {bar} {count:4d} ({percentage:5.1f}%)")
    
    print("\n" + "="*80)
    print("PROJECT STATUS: ~30% COMPLETE")
    print("="*80)
    print("\nCompleted:")
    print("  ✓ Dataset exploration and structure analysis")
    print("  ✓ Feature extraction from physiological sensors")
    print("  ✓ Data preprocessing and windowing")
    print("  ✓ Emotion label assignment")
    print("  ✓ Data quality assessment")
    
    print("\nNext Steps:")
    print("  ⚬ Train machine learning models")
    print("  ⚬ Model evaluation and optimization")
    print("  ⚬ Export model for embedded systems")
    print("  ⚬ Develop hardware integration code")
    print("  ⚬ Build mobile app for data visualization")
    
    print("\n" + "="*80 + "\n")
    
    return final_df


if __name__ == "__main__":
    try:
        result_df = main()
        print("✓ Analysis pipeline completed successfully!")
    except Exception as e:
        print(f"\n❌ Error in analysis pipeline: {e}")
        import traceback
        traceback.print_exc()
