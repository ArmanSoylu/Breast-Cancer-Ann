# Breast cancer classification with a neural network

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

A small Keras network that classifies breast tumors as malignant or benign from 30 cell measurements. Made together with a friend as a university project. The notebook text is in Turkish.

**Test accuracy: 98.8%** (169 of 171 tumors)

## Data

Breast Cancer Wisconsin (Diagnostic): 569 patients, 30 numeric features such as radius, texture and concavity. The ID and the empty last column are dropped.

<img src="docs/correlation.png" alt="Correlation matrix of the 30 features" width="620">

Many features are strongly correlated (radius, perimeter and area measure nearly the same thing), so a much smaller input would probably work too.

## Method

1. Split 70/30 into train and test (`random_state=42`)
2. Standardize the features, fitted on the training split only
3. Train a network with two hidden layers of 16 ReLU units and a sigmoid output
4. RMSprop, binary cross-entropy, batch size 64, 200 epochs

## Results

| Class | Precision | Recall | F1 | Tumors |
|---|---|---|---|---|
| benign | 0.99 | 0.99 | 0.99 | 108 |
| malignant | 0.98 | 0.98 | 0.98 | 63 |

| | Predicted benign | Predicted malignant |
|---|---|---|
| **Benign** | 107 | 1 |
| **Malignant** | 1 | 62 |

## Evaluation

In medicine the costly mistake is a missed malignant tumor. The model misses 1 of 63. Some caution is needed when reading the numbers:

- **The test score is optimistic.** The settings were chosen by comparing test results (a first version reached about 95%). A separate validation set or cross-validation would give a fairer number.
- **Dropout is not active.** The notebook creates the dropout layers but never adds them to the model. Training accuracy reaches 100%, so the network does fit the training data completely.
- **The test set is small.** One tumor more or less changes the accuracy by 0.6 points.
- **No baseline.** Logistic regression is known to do very well on this dataset and should be the first comparison.

This is a learning project, not a diagnostic tool.

## Run it

Open [`Breast_cancer_ann.ipynb`](Breast_cancer_ann.ipynb) in Google Colab and upload the dataset as `/content/data.csv`. The notebook links to the file.

Requirements: `tensorflow`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`
