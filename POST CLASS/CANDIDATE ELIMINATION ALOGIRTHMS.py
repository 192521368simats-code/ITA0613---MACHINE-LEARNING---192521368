import pandas as pd
import numpy as np
import io

# ==========================================
# 1. LOAD THE CSV DATASET
# ==========================================

try:
    data = pd.read_csv('/content/training_data.csv')
except FileNotFoundError:
    print("Warning: '/content/training_data.csv' not found. Creating a default sample dataset instead.\n")
    # Default standard dataset for Candidate Elimination (e.g., EnjoySport)
    default_csv = """Sky,Temp,Humidity,Wind,Water,Forecast,EnjoySport
Sunny,Warm,Normal,Strong,Warm,Same,Yes
Sunny,Warm,High,Strong,Warm,Same,Yes
Rainy,Cold,High,Strong,Warm,Change,No
Sunny,Warm,High,Strong,Cool,Change,Yes"""
    data = pd.read_csv(io.StringIO(default_csv))

print("CANDIDATE ELIMINATION ALGORITHM")
print("=" * 60)

print("\nTRAINING DATASET:")
print(data.to_string(index=False))

# Separate input and target
X = data.iloc[:, :-1].values
Y = data.iloc[:, -1].values

n = X.shape[1]

print("\nINPUT ATTRIBUTES (X):")
print(X)

print("\nTARGET OUTPUT (Y):")
print(Y)

# ==========================================
# 2. INITIALIZE S AND G
# ==========================================

S = ['0'] * n
G = [['?' for _ in range(n)]]

print("\nINITIAL SPECIFIC BOUNDARY (S):")
print(S)

print("\nINITIAL GENERAL BOUNDARY (G):")
print(G)

# ==========================================
# 3. DEFINE HELPER FUNCTIONS
# ==========================================

def covers(h, x):
    return all(
        h[i] == '?' or h[i] == x[i]
        for i in range(len(h))
    )


def more_general(h1, h2):
    return all(
        h1[i] == '?' or h1[i] == h2[i]
        for i in range(len(h1))
    )


# ==========================================
# 4. CANDIDATE ELIMINATION ALGORITHM
# ==========================================

print("\n\nCANDIDATE ELIMINATION PROCESS")
print("=" * 60)

for i, example in enumerate(X):

    print("\nTRAINING EXAMPLE:", i + 1)
    print("INPUT:", example)
    print("TARGET:", Y[i])

    if Y[i] == 'Yes':

        # Remove inconsistent hypotheses from G
        G = [g for g in G if covers(g, example)]

        # Generalize S minimally
        for j in range(n):

            if S[j] == '0':
                S[j] = example[j]

            elif S[j] != example[j]:
                S[j] = '?'

        # Keep G hypotheses at least as general as S
        G = [g for g in G if more_general(g, S)]

    else:

        # Specialize G for negative examples
        new_G = []

        for g in G:

            if covers(g, example):

                for j in range(n):

                    if (g[j] == '?' and
                        S[j] != '0' and
                        S[j] != example[j]):

                        h = g.copy()
                        h[j] = S[j]

                        if covers(h, S):
                            new_G.append(h)

            else:
                new_G.append(g)

        G = new_G

    # Remove duplicate hypotheses
    G = [
        list(h) for h in
        dict.fromkeys(tuple(g) for g in G)
    ]

    # Remove hypotheses that are not general enough
    G = [g for g in G if more_general(g, S)]

    print("\nSPECIFIC BOUNDARY S:")
    print(S)

    print("\nGENERAL BOUNDARY G:")
    for g in G:
        print(g)

    print("-" * 60)


# ==========================================
# 5. DISPLAY FINAL VERSION SPACE
# ==========================================

print("\nFINAL VERSION SPACE")
print("=" * 60)

print("FINAL SPECIFIC BOUNDARY S:")
print(S)

print("\nFINAL GENERAL BOUNDARY G:")
for g in G:
    print(g)


# ==========================================
# 6. CLASSIFY UNSEEN INSTANCES
# ==========================================

def classify(instance):

    s_match = covers(S, instance)

    g_match = any(
        covers(g, instance) for g in G
    )

    if s_match:
        return "POSITIVE"

    elif not g_match:
        return "NEGATIVE"

    else:
        return "UNCERTAIN"


print("\n\nUNSEEN INSTANCE CLASSIFICATION")
print("=" * 60)

test_data = [
    ['Sunny', 'Warm', 'Normal', 'Strong', 'Cool', 'Same'],
    ['Rainy', 'Cold', 'High', 'Strong', 'Warm', 'Change'],
    ['Sunny', 'Cold', 'High', 'Strong', 'Cool', 'Same']
]

for instance in test_data:

    result = classify(instance)

    print("\nInstance:", instance)
    print("Classification:", result)


# ==========================================
# 7. DEBUGGING GENERAL BOUNDARY G
# ==========================================

print("\n\nDEBUGGING GENERAL BOUNDARY G")
print("=" * 60)

print("\nBEFORE DEBUGGING:")
print("S =", S)
print("G =", G)

# Add an intentionally invalid hypothesis
invalid_hypothesis = [
    'Rainy', 'Cold', 'High',
    'Strong', 'Warm', 'Change'
]

G_test = G + [invalid_hypothesis]

print("\nG SET WITH INVALID HYPOTHESIS:")
for g in G_test:
    print(g)

# Remove hypotheses inconsistent with negative examples
corrected_G = []

for g in G_test:

    valid = more_general(g, S)

    for i in range(len(X)):

        if Y[i] == 'No' and covers(g, X[i]):
            valid = False
            break

    if valid:
        corrected_G.append(g)

# Remove duplicates
G = [
    list(h) for h in
    dict.fromkeys(tuple(g) for g in corrected_G)
]

print("\nAFTER DEBUGGING:")
print("FINAL CORRECTED G:")

for g in G:
    print(g)


# ==========================================
# 8. FINAL RESULT
# ==========================================

print("\n\nEXPERIMENT COMPLETED")
print("=" * 60)

print("Specific Boundary:", S)
print("General Boundary:", G)

print("\nCandidate Elimination Algorithm executed successfully!")