# Breast Cancer Diagnostic Predictor

## Project Overview
This project is a machine learning classification pipeline designed to predict whether a breast mass is malignant or benign based on digitized image measurements. In medical diagnostics, minimizing False Negatives is critical; therefore, this pipeline specifically optimizes for **Recall** to ensure malignant cases are not missed.

## Tech Stack
* **Language:** Python
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (Random Forest, SVM, Logistic Regression, GridSearchCV)
* **Visualization:** Matplotlib, Seaborn

## Dataset
The dataset utilized is the Breast Cancer Wisconsin (Diagnostic) dataset. It contains 30 numerical features computed from digitized images of cell nuclei, including metrics like radius, texture, perimeter, and area.

## Methodology
1. **Data Preprocessing:** Handled missing values, dropped non-predictive IDs, and mapped categorical target variables (`M` = 1, `B` = 0).
2. **Feature Scaling:** Applied `MinMaxScaler` to normalize the diverse range of cell measurements, ensuring distance-based algorithms could process the data effectively.
3. **Model Benchmarking:** Evaluated multiple baseline algorithms (Logistic Regression, Support Vector Machines, Random Forest) to establish a performance baseline.
4. **Hyperparameter Tuning:** Implemented `GridSearchCV` on the Random Forest Classifier to systematically find the mathematical best fit, specifically optimizing for the `recall` metric.

## Key Results
* Successfully evaluated multiple classification algorithms.
* Optimized the Random Forest model to prioritize Recall, ensuring the highest possible detection rate for malignant tumors.

## How to Run
1. Clone this repository.
2. Install the required libraries: `pip install pandas numpy scikit-learn matplotlib seaborn`
3. Run the python script to train the model and view the classification report.

## Data Source & Attribution
The dataset used in this project is the Breast Cancer Wisconsin (Diagnostic) Data Set, provided by the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data). 

**Citation:** Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B.