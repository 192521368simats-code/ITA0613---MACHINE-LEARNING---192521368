import pandas as pd
import numpy as np
import os

# =====================================
# 0. CREATE DATASET IF NOT EXISTS
# =====================================

file_path = '/content/training_data.csv'

if not os.path.exists(file_path):
    # Standard EnjoySport training dataset
    sample_data = {
        'Sky': ['Sunny', 'Sunny', 'Rainy', 'Sunny'],
        'AirTemp': ['Warm', 'Warm', 'Cold', 'Warm'],
        'Humidity': ['Normal', 'High', 'High', 'High'],
        'Wind': ['Strong', 'Strong', 'Strong', 'Strong'],
        'Water': ['Warm', 'Warm', 'Warm', 'Cool'],
        'Forecast': ['Same', 'Same', 'Change', 'Same'],
        'EnjoySport': ['Yes', 'Yes', 'No', 'Yes']
    }
    df = pd.DataFrame(sample_data)
    df.to_csv(file_path, index=False)
    print(f"Sample dataset created at {file_path}\n")

# =====================================
# 1. LOAD THE DATASET
# =====================================

data = pd.read_csv(file_path)

print("TRAINING DATASET")
print(data.to_string(index=False))

# Separate input and target
X = data.iloc[:, :-1].values
Y = data.iloc[:, -1].values

num_attributes = X.shape[1]

# =====================================
# 2. INITIALIZE HYPOTHESIS
# =====================================

S = ['0'] * num_attributes

print("\nINITIAL HYPOTHESIS:")
print(S)

# =====================================
# 3. FIND-S ALGORITHM
# =====================================

print("\nFIND-S ALGORITHM PROCESS")
print("=" * 60)

for i in range(len(X)):

    print("\nTraining Example:", i + 1)
    print("Input:", X[i])
    print("Target:", Y[i])

    # Consider only positive examples
    if Y[i] == 'Yes':

        for j in range(num_attributes):

            if S[j] == '0':
                S[j] = X[i][j]

            elif S[j] != X[i][j]:
                S[j] = '?'

        print("Updated Hypothesis:", S)

    else:
        print("Negative example ignored.")

    print("-" * 60)

# =====================================
# 4. FINAL HYPOTHESIS
# =====================================

print("\nFINAL HYPOTHESIS:")
print(S)

# =====================================
# 5. CLASSIFY UNSEEN INSTANCES
# =====================================

def predict(instance):

    for j in range(num_attributes):

        if S[j] != '?' and S[j] != instance[j]:
            return "NEGATIVE"

    return "POSITIVE"

test_data = [
    ['Sunny', 'Warm', 'Normal', 'Strong', 'Cool', 'Same'],
    ['Rainy', 'Cold', 'High', 'Strong', 'Warm', 'Change'],
    ['Sunny', 'Warm', 'High', 'Strong', 'Warm', 'Same']
]

print("\nUNSEEN INSTANCE CLASSIFICATION")
print("=" * 60)

for instance in test_data:

    print("\nInstance:", instance)
    print("Prediction:", predict(instance))

# =====================================
# 6. FINAL RESULT
# =====================================

print("\nEXPERIMENT COMPLETED")
print("Final Specific Hypothesis:", S)
print("Find-S Algorithm executed successfully!")


OUTPUT:

       TRAINING DATASET
  Sky AirTemp Humidity   Wind Water Forecast EnjoySport
Sunny    Warm   Normal Strong  Warm     Same        Yes
Sunny    Warm     High Strong  Warm     Same        Yes
Rainy    Cold     High Strong  Warm   Change         No
Sunny    Warm     High Strong  Cool     Same        Yes

INITIAL HYPOTHESIS:
['0', '0', '0', '0', '0', '0']

FIND-S ALGORITHM PROCESS
============================================================

Training Example: 1
Input: ['Sunny' 'Warm' 'Normal' 'Strong' 'Warm' 'Same']
Target: Yes
Updated Hypothesis: ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same']
------------------------------------------------------------

Training Example: 2
Input: ['Sunny' 'Warm' 'High' 'Strong' 'Warm' 'Same']
Target: Yes
Updated Hypothesis: ['Sunny', 'Warm', '?', 'Strong', 'Warm', 'Same']
------------------------------------------------------------

Training Example: 3
Input: ['Rainy' 'Cold' 'High' 'Strong' 'Warm' 'Change']
Target: No
Negative example ignored.
------------------------------------------------------------

Training Example: 4
Input: ['Sunny' 'Warm' 'High' 'Strong' 'Cool' 'Same']
Target: Yes
Updated Hypothesis: ['Sunny', 'Warm', '?', 'Strong', '?', 'Same']
------------------------------------------------------------

FINAL HYPOTHESIS:
['Sunny', 'Warm', '?', 'Strong', '?', 'Same']

UNSEEN INSTANCE CLASSIFICATION
============================================================

Instance: ['Sunny', 'Warm', 'Normal', 'Strong', 'Cool', 'Same']
Prediction: POSITIVE

Instance: ['Rainy', 'Cold', 'High', 'Strong', 'Warm', 'Change']
Prediction: NEGATIVE

Instance: ['Sunny', 'Warm', 'High', 'Strong', 'Warm', 'Same']
Prediction: POSITIVE

EXPERIMENT COMPLETED
Final Specific Hypothesis: ['Sunny', 'Warm', '?', 'Strong', '?', 'Same']
Find-S Algorithm executed successfully!
