Predicting Hospital Readmission and Length of Stay

Project Overview

Hospital readmissions and prolonged hospital stays are major challenges in healthcare, leading to increased treatment costs, resource utilization, and patient burden. This project leverages Electronic Health Records (EHR) data and Machine Learning techniques to predict:
* Whether a patient is likely to be readmitted after discharge.
* The expected length of hospital stay (LOS).

The project demonstrates a complete data science workflow, including data preprocessing, feature engineering, exploratory data analysis, predictive modeling, model evaluation, and model serialization for future deployment.

Objectives
* Predict patient readmission using classification models.
* Estimate the patient's length of stay using regression models.
* Analyze patterns associated with high-risk patients.
* Build reusable machine learning models for future deployment.

---

 Dataset
The project uses an **Electronic Health Records (EHR)** dataset containing patient demographics, hospital admission details, diagnosis-related information, and clinical variables.

Key Features
* Age
* Gender
* Admission Source
* Admission Diagnosis
* Hospital Admission Offset
* Hospital Discharge Offset
* Unit Visit Number
* Hospital Details
* Patient Stay Information

---

 Technologies Used
* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Pickle

---

 Project Workflow
 
1. Data Loading

* Import EHR dataset
* Explore dataset structure
* Identify missing values

2. Data Preprocessing

* Handle missing numerical values using median imputation.
* Fill missing categorical values with **"Unknown"**.
* Convert age into numeric format.
* Remove unnecessary identifier columns.
* Encode categorical variables using Label Encoding.

---

 3. Feature Engineering

Created two new target variables:
 ### Readmission
```python
readmitted = 1 if unitvisitnumber > 1 else 0
```
### Length of Stay
Calculated using:
```python
(hospitaldischargeoffset - hospitaladmitoffset) / 1440
```

to convert minutes into days.
---
4. Exploratory Data Analysis (EDA)

Visualizations include:

* Readmission distribution
* Length of stay distribution
* Readmission probability by age group

---

 5. Machine Learning Models

### Classification

**Goal:** Predict patient readmission.

Models Used:

* Logistic Regression
* Random Forest Classifier

Evaluation Metric:

* Precision
* Recall
* F1-score
* Accuracy

---

### Regression

**Goal:** Predict patient Length of Stay.

Model Used:

* Random Forest Regressor

Evaluation Metrics:

* RMSE (Root Mean Squared Error)
* R² Score

---

 6. High-Risk Patient Analysis

Patients were identified as high risk if:

* Readmitted
* Length of stay greater than the dataset median

This helps identify patients requiring additional monitoring.

---

 7. Model Serialization

The following files are saved for future deployment:

| File                    | Purpose                                          |
| ----------------------- | ------------------------------------------------ |
| `readmission_model.pkl` | Random Forest Classification Model               |
| `los_model.pkl`         | Random Forest Regression Model                   |
| `feature_columns.pkl`   | Feature list used during training                |
| `label_encoder.pkl`     | Label Encoder                                    |
| `encoders.pkl`          | Dictionary of encoders for categorical variables |

---

 Results

 Readmission Prediction

Models evaluated:

* Logistic Regression
* Random Forest Classifier

Random Forest achieved better predictive performance by capturing complex relationships in the patient data.

 Length of Stay Prediction

Random Forest Regressor successfully estimated hospital stay duration using patient characteristics and admission information.

---

Project Structure
Predicting-Hospital-Readmission-and-Length-of-Stay/
│
├── EHR.csv
├── Predicting_Hospital_Readmission.ipynb
├── readmission_model.pkl
├── los_model.pkl
├── feature_columns.pkl
├── label_encoder.pkl
├── encoders.pkl
├── README.md
```

---

Future Improvements
* Hyperparameter tuning using GridSearchCV or RandomizedSearchCV
* Feature selection to improve model performance
* Cross-validation for more robust evaluation
* Model explainability using SHAP or LIME
* Deployment using Flask, FastAPI, or Streamlit
* Integration with real-time Electronic Health Record systems

---
 Skills Demonstrated
* Data Cleaning
* Missing Value Handling
* Feature Engineering
* Exploratory Data Analysis
* Data Visualization
* Classification
* Regression
* Model Evaluation
* Model Serialization
* Healthcare Analytics
* Machine Learning with Scikit-learn

---

 Author
Maria Magdalene
M.Sc. Data Science
This project was developed as part of my machine learning and healthcare analytics portfolio to demonstrate predictive modeling using Electronic Health Records (EHR) data.
