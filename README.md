
# Road Accident Severity Prediction with Deep Learning

## Project Overview

This project investigates the application of deep learning
and machine learning techniques to predict road accident
severity based on road characteristics, weather conditions,
lighting, temporal information and vehicle-related factors.

The model classifies accidents into three severity categories:

- Slight
- Serious
- Fatal

An embedding-based neural network is implemented using
PyTorch and compared against two classical machine learning
models to evaluate its effectiveness in imbalanced
multiclass classification.

The project uses 60,000 synthetically generated accident
records, allowing the entire experimental pipeline to be
executed without external dataset dependencies.

**Note:** The experimental results demonstrate model
performance on synthetic data and do not establish
predictive accuracy on real-world accident records.

---

## Project Objectives

- Implement deep learning for multiclass classification.
- Investigate class imbalance in accident severity prediction.
- Apply categorical embeddings and feature engineering.
- Implement focal loss and cost-sensitive learning.
- Compare neural networks with classical ML algorithms.
- Evaluate model performance using statistical metrics.
- Analyse feature importance and model limitations.
- Develop a reproducible machine learning pipeline.

---


## System Architecture

```text
Synthetic Data Generation
          |
          v
Initial Data Cleaning
          |
          v
Stratified Train-Validation-Test Split
          |
          v
Training-Fitted Preprocessing
          |
          v
Feature Engineering and Transformation
          |
          v
Categorical Embeddings + Numerical Features
          |
          v
Deep Neural Network Training
          |
          v
Validation-Based Model Selection
          |
          v
Class Decision Scale Tuning
          |
          v
Held-Out Test Set Evaluation
          |
          v
Baseline Comparison and Feature Importance
          |
          v
Accident Severity Prediction
```


## Dataset

The project uses a programmatically generated synthetic
dataset containing 60,000 accident records.

### Dataset Distribution

| Severity | Records | Percentage |
|---|---:|---:|
| Slight | 48,000 | 80% |
| Serious | 10,200 | 17% |
| Fatal | 1,800 | 3% |
| Total | 60,000 | 100% |

### Dataset Splitting

| Dataset | Approximate Records | Percentage |
|---|---:|---:|
| Training | 42,000 | 70% |
| Validation | 9,000 | 15% |
| Testing | 9,000 | 15% |

Stratified sampling is used to preserve the class
distribution across all three datasets.
Actual split sizes may vary slightly due to rounding.

### Input Features

The model uses 16 input features across five categories.

| Category | Features |
|---|---|
| Road | Road type, junction, road surface, area type, pedestrian crossing, speed limit |
| Environment | Weather, lighting conditions |
| Temporal | Hour, month, day of week |
| Vehicle | Vehicle type, vehicle age, number of vehicles |
| Driver | Driver age, driver gender |

---

## Methodology

### 1. Data Preprocessing

- Missing-value handling
- Data cleaning
- Categorical feature encoding
- Numerical feature standardisation
- Stratified dataset splitting

Preprocessing parameters are fitted using training
data to reduce the risk of data leakage.

### 2. Feature Engineering

Categorical variables such as weather conditions and
vehicle types are represented through learnable
embeddings instead of traditional one-hot encoding.

Hour and month are transformed using sine and cosine
functions to preserve their cyclical relationships.

An additional night-time indicator is derived from
the hour of the accident.

### 3. Deep Learning Architecture

The model uses an embedding-based multilayer
perceptron designed for structured tabular data.

```text
Categorical Inputs       Numerical Inputs
        |                       |
Learnable Embeddings     Standardisation
        |                       |
        +-----------+-----------+
                    |
          Feature Concatenation
                    |
          Dense Layer (256 units)
          Batch Normalisation
          ReLU + Dropout
                    |
          Dense Layer (128 units)
          Batch Normalisation
          ReLU + Dropout
                    |
          Dense Layer (64 units)
          Batch Normalisation
          ReLU + Dropout
                    |
             Output Layer
               (3 units)
                    |
                Softmax
                    |
        Severity Classification
```

The neural network contains approximately 54,000
trainable parameters.

### 4. Handling Class Imbalance

The dataset is highly imbalanced, with fatal accidents
representing only 3% of all records.

To address this challenge, the following techniques
are implemented:

- Class-weighted focal loss
- Macro-F1-based model selection
- Validation-based class decision scale tuning
- Stratified sampling

Focal loss reduces the influence of easily classified
examples while placing greater emphasis on difficult
examples.

The best-performing model checkpoint is selected
using validation macro-F1 rather than accuracy alone.

Class decision scales are tuned exclusively on the
validation set without using the test set.

### 5. Baseline Models

The neural network is compared against:

- Logistic Regression
- Gradient Boosting
- Majority-class reference baseline

This comparison helps evaluate whether deep learning
provides meaningful improvements over simpler
classification approaches.

---

## Experimental Results

All models are evaluated using 9,000 held-out
synthetic test records.

### Model Performance Comparison

| Model | Accuracy | Macro-F1 | ROC-AUC | Serious Recall | Fatal Recall |
|---|---:|---:|---:|---:|---:|
| Neural Network | 0.789 | 0.548 | 0.842 | 0.488 | 0.289 |
| Logistic Regression | 0.670 | 0.476 | 0.821 | 0.431 | 0.696 |
| Gradient Boosting | 0.683 | 0.498 | 0.827 | 0.514 | 0.582 |

### Majority-Class Baseline

A classifier that predicts every accident as Slight
would achieve:

- Accuracy: 80%
- Macro-F1: approximately 0.296
- Serious Recall: 0%
- Fatal Recall: 0%

Although the neural network achieves slightly lower
accuracy than the majority-class baseline, its higher
macro-F1 score demonstrates better classification
performance across severity categories.

### Interpretation of Results

The neural network achieves the highest macro-F1
and ROC-AUC scores among the trained models.

However, Logistic Regression and Gradient Boosting
achieve higher recall for fatal accidents.

This demonstrates the trade-off between overall
classification performance and minority-class
detection in imbalanced classification problems.

The results highlight the importance of evaluating
models using multiple metrics rather than relying
solely on accuracy.

---

## Model Evaluation and Visualisations

The project generates several analytical outputs
to investigate model performance and behaviour.

| Visualisation | Purpose |
|---|---|
| Confusion Matrix | Evaluates classification errors across severity classes |
| ROC Curves | Measures class discrimination capability |
| Training and Validation Curves | Analyses training convergence and potential overfitting |
| Model Performance Comparison | Compares neural networks with classical ML models |
| Permutation Feature Importance | Identifies influential input features |

### Generated Outputs

- Confusion matrix
- ROC curves
- Training and validation curves
- Model comparison charts
- Permutation feature importance chart
- Feature importance scores
- Evaluation metrics
- Training history

All generated visualisations and experimental
results are available in the outputs directory
within the project archive.

---

## Model Explainability

Permutation feature importance is used to investigate
the contribution of individual input features.

Each feature is independently shuffled to measure
its effect on model performance.

The five most influential features identified are:

1. Speed limit
2. Urban or rural area
3. Vehicle type
4. Hour of day
5. Lighting conditions

These findings reflect relationships learned from
the synthetic data generation process and should
not be interpreted as causal evidence about
real-world road accidents.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning implementation |
| Scikit-learn | Preprocessing and classical ML models |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Matplotlib | Model evaluation visualisations |
| Seaborn | Statistical visualisations |

---

## Installation and Execution

### Prerequisites

- Python 3.9 or newer
- pip package manager
- CPU or CUDA-compatible GPU
- Git Bash or WSL for running shell scripts on Windows

### Step 1: Extract the Project

Download and extract the project archive.

Open a terminal inside the extracted project
directory.

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux or macOS:

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Generate Synthetic Data

```bash
python -m src.data_generator --n 60000
```

### Step 5: Train the Neural Network

```bash
python -m src.train
```

### Step 6: Evaluate Model Performance

```bash
python -m src.evaluate
```

### Step 7: Run a Sample Prediction

```bash
python -m src.predict
```

### Execute the Complete Pipeline

```bash
bash run_all.sh
```

The execution script generates the dataset, trains
the model, evaluates performance and executes
a sample prediction.

Execution time depends on the hardware and
training configuration.

---

## Custom Accident Prediction

The prediction module accepts a custom accident
scenario in JSON format.

Example input:

```json
{
  "road_type": "Single carriageway",
  "weather": "Raining",
  "light_condition": "Darkness - no lights",
  "road_surface": "Wet or damp",
  "junction": "None",
  "area_type": "Rural",
  "day_of_week": "Sat",
  "vehicle_type": "Motorcycle",
  "driver_gender": "Male",
  "pedestrian_crossing": "None within 50m",
  "speed_limit": 60,
  "num_vehicles": 2,
  "driver_age": 24,
  "vehicle_age": 6,
  "hour": 2,
  "month": 11
}
```

The input JSON is passed to the prediction module
using the --json argument.

The prediction module returns:

- Predicted accident severity
- Slight accident probability
- Serious accident probability
- Fatal accident probability

The final prediction is selected using
validation-tuned class decision scales.

Therefore, the predicted class may differ from
the class with the highest raw model probability.

These probabilities have not been calibrated
for real-world risk estimation.

---

## Project Structure

```text
road_accident_severity/
|
|-- README.md
|-- requirements.txt
|-- run_all.sh
|-- .gitignore
|
|-- data/
|   Generated datasets and train/test splits
|
|-- models/
|   Trained neural network and preprocessor
|
|-- outputs/
|   Confusion matrix
|   ROC curves
|   Training curves
|   Model comparison
|   Feature importance
|   Evaluation metrics
|   Training history
|
|-- src/
    |-- config.py
    |-- data_generator.py
    |-- preprocess.py
    |-- model.py
    |-- train.py
    |-- evaluate.py
    |-- predict.py
    |-- utils.py
```

### Source File Descriptions

| File | Description |
|---|---|
| config.py | Feature definitions and model hyperparameters |
| data_generator.py | Synthetic accident data generation |
| preprocess.py | Data cleaning, encoding and splitting |
| model.py | Neural network architecture and focal loss |
| train.py | Model training and validation |
| evaluate.py | Baseline comparison, metrics and plots |
| predict.py | Individual accident severity prediction |
| utils.py | Supporting functions and decision scale tuning |
| requirements.txt | Project dependencies |
| run_all.sh | End-to-end pipeline execution |

---

## Extending the Project to Real-World Data

Potential datasets for future experimentation include:

- UK STATS19 Road Safety Dataset
- UK Road Safety and Accident Datasets
- US Accidents Dataset

Real-world datasets must be mapped to the required
input feature schema and severity categories.

Target labels:

- 0: Slight
- 1: Serious
- 2: Fatal

Additional preprocessing and feature mapping
may be required because different datasets use
different severity definitions and coding systems.

After preparing a compatible dataset, the training
pipeline can be executed using:

```bash
python -m src.train --data your_file.csv
python -m src.evaluate
```

The current implementation has been tested using
the synthetic dataset. Real-world dataset
compatibility has not yet been established.

---

## Potential Applications

This project provides an experimental foundation
for further research in:

- Intelligent transportation systems
- Road safety analytics
- Accident severity modelling
- Emergency response research
- Applied artificial intelligence
- Imbalanced multiclass classification
- Explainable machine learning

Real-world deployment would require external
validation, probability calibration and appropriate
safety assessments.

---

## Limitations

- The dataset consists entirely of synthetic records.
- The model learns relationships introduced by the
  synthetic data generation process.
- Fatal accident recall remains comparatively low.
- Geographic and real-time traffic information
  are not included.
- Important factors such as impact speed and seatbelt
  usage are not represented.
- Model probabilities have not been calibrated.
- Real-world generalisation has not been established.

This project is intended for educational and
experimental purposes and should not be used
for real-world road safety or emergency decisions.

---

## Future Enhancements

- Train and evaluate models using real accident data.
- Conduct detailed exploratory data analysis.
- Incorporate geographical and traffic information.
- Integrate external weather datasets.
- Compare alternative tabular deep learning architectures.
- Experiment with TabTransformer.
- Improve minority-class detection.
- Compare alternative loss functions.
- Implement probability calibration.
- Integrate SHAP-based model explainability.
- Conduct repeated stratified experiments.
- Develop an interactive Streamlit prediction interface.

---

## Key Learning Outcomes

- Artificial intelligence for structured data
- Deep neural network architecture design
- Categorical entity embeddings
- Multiclass classification
- Imbalanced machine learning
- Cost-sensitive learning
- Feature engineering
- Statistical model evaluation
- Model interpretability
- Reproducible machine learning workflows

---

## Author

**Rana Nandy**

Bachelor of Technology in Computer Science and Engineering

SRM Institute of Science and Technology (SRMIST)

Technical Interests:

Artificial Intelligence, Machine Learning, Deep Learning,
Natural Language Processing and Data Engineering.
