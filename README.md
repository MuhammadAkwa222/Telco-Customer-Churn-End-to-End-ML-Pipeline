# Telco-Customer-Churn-End-to-End-ML-Pipeline
This repository contains a production-ready machine learning pipeline built with Scikit-learn to predict customer churn. The project demonstrates the transition from raw data to a serialized, deployable model using the Scikit-learn Pipeline API.

Project Objective
The goal is to build a reusable pipeline that automates:

Data Acquisition: Automatic downloading of the Telco Churn dataset via kagglehub.

Preprocessing: Handling missing values, scaling numerical features, and encoding categorical variables.

Model Selection: Comparing LogisticRegression and RandomForestClassifier.

Optimization: Hyperparameter tuning using GridSearchCV.

Model Persistence: Exporting the final pipeline as a .joblib file for instant deployment.


Tech Stack
Language: Python 3.x

Data Handling: Pandas, NumPy

Machine Learning: Scikit-learn

Automation: kagglehub

Model Export: joblib


Pipeline ArchitectureThe pipeline is designed to prevent data leakage by bundling transformers and estimators together.1. Data PreprocessingNumerical Features: Imputed with median (to handle empty TotalCharges) and scaled using StandardScaler.Categorical Features: Transformed using OneHotEncoder with handle_unknown='ignore' to ensure the model doesn't crash on new, unseen categories in production.2. Model TuningWe used GridSearchCV with 5-fold cross-validation to optimize the F1-Score, ensuring a balance between Precision and Recall.ModelHyperparameters TestedLogistic RegressionC: [0.1, 1, 10]Random Forestn_estimators: [100, 200], max_depth: [None, 10]🚀 Getting Started1. InstallationBashpip install pandas scikit-learn kagglehub joblib
2. Running the PipelineRun the main script to download the data, train the model, and export the pipeline:Bashpython train_pipeline.py
3. Using the Exported ModelOnce telco_churn_final_v1.joblib is generated, you can load it in any environment (like a Streamlit app or Flask API) without needing to rewrite any preprocessing code:Pythonimport joblib
import pandas as pd

# Load the entire pipeline
model = joblib.load('telco_churn_final_v1.joblib')

# Predict on new raw data
new_data = pd.DataFrame([...]) 
prediction = model.predict(new_data)
ResultsThe pipeline automatically selects the best performing model. In recent runs, Logistic Regression with high regularization typically yields the most stable results for this specific dataset.
