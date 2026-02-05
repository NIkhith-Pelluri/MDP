# Emotion-Tracking Wearable Wristband Project

## 🎯 Project Overview
A wearable wristband that monitors physiological signals to detect and classify emotional states (Calm, Mild Stress, High Stress) and provides real-time feedback to users.

## 📊 Dataset: WESAD (Wearable Stress and Affect Detection)
The WESAD dataset contains multimodal physiological data from wearable sensors:
- **15 subjects** (S2-S17)
- **Sensors**: Heart Rate, Skin Temperature, Accelerometer, EDA, BVP
- **Protocol**: Baseline → Stress → Amusement → Meditation

## 🔬 Current Progress (~30% Complete)

### ✅ Completed Tasks

#### 1. Data Exploration (`data_exploration.py`)
- Automated subject discovery and data loading
- Comprehensive sensor data analysis
- Sampling rate verification
- Data quality assessment
- Summary statistics generation

**Key Features:**
- Discovers all subjects in dataset
- Analyzes HR, TEMP, ACC, BVP, EDA sensors
- Reports sampling rates, duration, and data ranges
- Exports summary to CSV

#### 2. Feature Engineering (`data_preprocessing.py`)
- Time-windowed feature extraction (60-second windows)
- Multi-sensor feature computation

**Extracted Features:**

**Heart Rate (7 features):**
- Mean HR, Standard Deviation
- Min/Max/Range
- RMSSD (Heart Rate Variability)
- HR change rate

**Temperature (7 features):**
- Mean, Std Dev, Min/Max/Range
- Temperature change rate
- Temperature slope

**Accelerometer (9 features):**
- Magnitude statistics (mean, std, max, min)
- 3-axis standard deviations
- Movement intensity
- Energy

**EDA (7 features):**
- Mean, Std Dev, Min/Max/Range
- Number of peaks
- EDA slope

**Total: ~30 features per window**

#### 3. Label Assignment (`label_extraction.py`)
- Emotion label extraction and mapping
- 3-class classification system:
  - **Calm** (0): Baseline + Meditation
  - **Mild Stress** (1): Amusement
  - **High Stress** (2): Stress
- Label distribution analysis
- Class balance assessment

#### 4. Integrated Pipeline (`main_analysis.py`)
- End-to-end data processing workflow
- Automated feature extraction for multiple subjects
- Label assignment and dataset creation
- Comprehensive analysis reports
- Export processed dataset for ML training

### 📈 Processing Results

**Dataset Statistics:**
- Processed: 5 subjects (~30% of dataset)
- Total windows: ~1000-2000 (varies by subject)
- Features per window: 30+
- Window duration: 60 seconds
- Output: `wesad_processed_dataset.csv`

### 🗂️ Project Structure

```
Multi disciplinary/
├── WESAD/                          # Dataset folder
│   ├── S2/, S3/, S4/, ... S17/    # Subject folders
│   │   ├── S*_E4_Data/            # E4 wristband data
│   │   │   ├── HR.csv             # Heart rate
│   │   │   ├── TEMP.csv           # Temperature
│   │   │   ├── ACC.csv            # Accelerometer
│   │   │   ├── EDA.csv            # Electrodermal activity
│   │   │   └── ...
│   │   ├── S*_quest.csv           # Questionnaire
│   │   └── S*_readme.txt          # Subject info
│   ├── wesad_processed_dataset.csv # Processed features + labels
│   └── wesad_summary.csv          # Dataset summary
│
├── data_exploration.py             # Step 1: Dataset exploration
├── data_preprocessing.py           # Step 2: Feature extraction
├── label_extraction.py             # Step 3: Label assignment
├── main_analysis.py                # Integrated pipeline
└── README.md                       # This file
```

### 🎯 Next Steps (70% Remaining)

#### Phase 2: Machine Learning (20%)
- [ ] Train classification models (Random Forest, XGBoost, Neural Networks)
- [ ] Model evaluation and cross-validation
- [ ] Hyperparameter tuning
- [ ] Feature importance analysis
- [ ] Model optimization for embedded systems

#### Phase 3: Hardware Integration (20%)
- [ ] Arduino/ESP32 firmware development
- [ ] Real-time sensor data acquisition
- [ ] Implement feature extraction on microcontroller
- [ ] Model inference on embedded system
- [ ] LED and vibration motor control
- [ ] Bluetooth communication setup

#### Phase 4: Mobile/Web Application (20%)
- [ ] Flask backend API development
- [ ] Mobile app (MIT App Inventor or native)
- [ ] Real-time emotion display
- [ ] Weekly trend reports and charts
- [ ] Relaxation tips recommendation system
- [ ] Data synchronization

#### Phase 5: Testing & Refinement (10%)
- [ ] System integration testing
- [ ] Real-world validation
- [ ] Battery optimization
- [ ] User interface improvements
- [ ] Documentation and deployment

## 🛠️ Technologies Used

### Data Analysis & ML
- **Python 3.x**
- **NumPy** - Numerical computing
- **Pandas** - Data manipulation
- **SciPy** - Signal processing
- **Scikit-learn** - Machine learning (upcoming)

### Hardware (Planned)
- **ESP32** - Microcontroller with BLE
- **MAX30102** - Pulse oximeter and heart rate sensor
- **MLX90614** - Non-contact temperature sensor
- **MPU6050** - Accelerometer/Gyroscope
- **RGB LED** - Visual feedback
- **Vibration Motor** - Haptic feedback

### Software (Planned)
- **Flask** - Backend API
- **Bluetooth Low Energy (BLE)** - Communication
- **MIT App Inventor / React Native** - Mobile app

## 📊 How to Run Current Analysis

### Prerequisites
```bash
pip install numpy pandas scipy
```

### Run Complete Analysis Pipeline
```bash
python main_analysis.py
```

### Individual Components
```bash
# Data exploration only
python data_exploration.py

# Feature extraction only
python data_preprocessing.py

# Label extraction test
python label_extraction.py
```

## 📝 Key Insights from Analysis

### Sensor Characteristics
- **HR**: Sampling rate ~1 Hz, range 40-200 BPM
- **TEMP**: Sampling rate ~4 Hz, range 28-36°C
- **ACC**: Sampling rate 32 Hz, 3-axis data

### Feature Quality
- All features computed successfully
- No missing values in processed data
- Features show good variability across emotion states

### Class Distribution
- Relatively balanced across 3 emotion classes
- Sufficient data for training robust models

## 🎓 Learning Outcomes
- Multimodal physiological data processing
- Time-series feature engineering
- Wearable sensor data analysis
- Real-time emotion classification systems
- Embedded ML deployment

## 📚 References
- WESAD Dataset: https://archive.ics.uci.edu/ml/datasets/WESAD
- E4 Wristband: Empatica E4 documentation
- Stress Detection: Research papers on physiological stress markers

---

**Project Status**: 🟢 30% Complete - Data Analysis Phase Done!

**Last Updated**: November 4, 2025
