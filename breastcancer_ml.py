from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score
from pandas.plotting import scatter_matrix
from sklearn.model_selection import GridSearchCV

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

#Obtain Data
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
names = ['id', 'diagnosis', 'radius_mean', 'texture_mean', 'perimeter_mean',
       'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean',
       'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
       'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
       'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se',
       'fractal_dimension_se', 'radius_worst', 'texture_worst',
       'perimeter_worst', 'area_worst', 'smoothness_worst',
       'compactness_worst', 'concavity_worst', 'concave points_worst',
       'symmetry_worst', 'fractal_dimension_worst', 'Unnamed: 32']
df = pd.read_csv(url, names=names)

models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Support Vector Machine": SVC(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

# id column has no use for machine learning
df.drop(['id'], axis=1, inplace=True)

#Drop the column with all missing values (na, NAN, NaN)
df = df.dropna(axis=1)

#Transform/Encode the column diagnosis
#Change all 'M' to 1 and all 'B' to 0 in the diagnosis col
dictionary = {'M':1, 'B':0}
df.diagnosis = [dictionary[item] for item in df.diagnosis]

#Get the correlation of the columns
df.corr()

plt.figure(figsize=(20,20))
sns.heatmap(df.iloc[:,1:].corr(), annot=True, fmt='.0%')
# Display the plot
plt.show()

# Split the data into independent 'X' and dependent 'Y' variables
X = df.iloc[:, 1:].values
Y = df.iloc[:, 0].values  #Get the target variable 'diagnosis' located at index=0

# Split the dataset into 75% Training set and 25% Testing set
from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.25, random_state = 0)

#Feature Scaling
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()

scaler.fit(X_train)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

# Train and test different models to compare models 
for name, model in models.items():
    model.fit(X_train, Y_train)
    predictions = model.predict(X_test)
    
    accuracy = accuracy_score(Y_test, predictions)
    recall = recall_score(Y_test, predictions) 
    
    print(f"{name}:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Recall:   {recall:.4f}\n")

#Using RandomForestClassifier method of ensemble class to use Random Forest Classification algorithm
from sklearn.ensemble import RandomForestClassifier
forest = RandomForestClassifier(random_state = 42)

# Hyperparameter tuning
param_grid = {
    'n_estimators': [10, 50, 100, 200], # Number of trees
    'criterion': ['gini', 'entropy'],   # How it measures splits
    'max_depth': [None, 10, 20, 30]     # Maximum depth of the trees
}
grid_search = GridSearchCV(estimator=forest, param_grid=param_grid, cv=5, scoring='recall', n_jobs=-1)

# Run the search on training data
grid_search.fit(X_train, Y_train)

# Print the best combination
print("Best Parameters Found:")
print(grid_search.best_params_)

best_rf_model = grid_search.best_estimator_
final_predictions = best_rf_model.predict(X_test)

print("\nOptimized Model Test Accuracy:", accuracy_score(Y_test, final_predictions))
print("Optimized Model Test Recall:", recall_score(Y_test, final_predictions))