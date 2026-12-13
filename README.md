# Machine Learning Projects

A collection of beginner-friendly Python exercises covering data preparation,
exploratory analysis, supervised learning, model selection, natural-language
preprocessing, clustering, and basic statistics. Each script is independent:
run it from the repository root so its relative dataset paths resolve.

> **Scope:** These are learning and experimentation scripts, not a single
> installable application or production-ready prediction service. Some scripts
> print results rather than saving models or plots.

## Contents

- [Projects at a glance](#projects-at-a-glance)
- [How the projects fit together](#how-the-projects-fit-together)
- [Setup](#setup)
- [Run a project](#run-a-project)
- [Data files](#data-files)
- [Notes and limitations](#notes-and-limitations)

## Projects at a glance

| Script | Topic | What it demonstrates | Data |
|---|---|---|---|
| [`project-1.py`](./project-1.py) | Insurance-cost regression | Cleaning, encoding, feature exploration, a chi-square analysis, and linear regression evaluated with R² and adjusted R² | [`insurance_.csv`](./insurance_.csv) |
| [`project-2.py`](./project-2.py) | Heart-disease classification | Categorical encoding and a comparison of logistic regression, KNN, Naive Bayes, decision tree, and SVM using accuracy and F1 | [`heart.csv`](./heart.csv) |
| [`student-success-predictor.py`](./student-success-predictor.py) | Student-performance classification | Model comparison, scaling, parameter search, stacking, bagging, boosting, and optional neural networks | [`student.csv`](./student.csv) |
| [`student-performance_predictor.py`](./student-performance_predictor.py) | Student-performance starter | An empty analysis scaffold; it currently imports common libraries but does not load data or train a model | None |
| [`gridsearchcv.py`](./gridsearchcv.py) | Iris classification and model selection | KNN and SVM, grid/randomized search, stacking, random forests, and boosting | Iris dataset loaded by Seaborn |
| [`titanic.py`](./titanic.py) | Titanic survival classification | Logistic regression, KNN, Naive Bayes, decision tree, SVM, and cross-validation | Titanic dataset loaded by Seaborn |
| [`NLP.py`](./NLP.py) | Text preprocessing | Reads emotion-labelled sentences and normalizes text by lowercasing and removing punctuation, digits, and non-ASCII characters | [`train.txt`](./train.txt) |
| [`unsupervised.py`](./unsupervised.py) | Unsupervised learning | K-means, DBSCAN, inertia (elbow-method data), and PCA visualization on generated data | Synthetic datasets |
| [`statistics-.py`](./statistics-.py) | Outlier detection | Uses the IQR rule to identify and filter outliers, then plots a boxplot | A small array defined in the script |

### Suggested learning path

1. Start with [`statistics-.py`](./statistics-.py) to see a simple statistical
   rule and visualization.
2. Try [`project-1.py`](./project-1.py) for a regression workflow and
   [`project-2.py`](./project-2.py) for binary classification.
3. Compare classifiers and model-selection strategies in
   [`titanic.py`](./titanic.py), [`gridsearchcv.py`](./gridsearchcv.py), and
   [`student-success-predictor.py`](./student-success-predictor.py).
4. Explore clustering and dimensionality reduction in
   [`unsupervised.py`](./unsupervised.py), then inspect the text-cleaning steps
   in [`NLP.py`](./NLP.py).

## How the projects fit together

The scripts explore different parts of a typical machine-learning workflow.
This high-level map is a learning guide; not every script implements every
stage.

```mermaid
flowchart TD
    A[Choose a project and dataset] --> B[Inspect and clean the data]
    B --> C[Encode categories and scale features where needed]
    C --> D{Learning task}
    D -->|Predict a number| E[Regression]
    D -->|Predict a category| F[Classification]
    D -->|Find groups or structure| G[Clustering and PCA]
    D -->|Prepare text| H[Text preprocessing]
    E --> I[Fit model and evaluate]
    F --> I
    G --> J[Inspect clusters and visualization]
    H --> K[Review normalized text]
```

### Typical supervised-learning flow

```mermaid
flowchart LR
    A[CSV data] --> B[Select target and features]
    B --> C[Train/test split]
    C --> D[Fit preprocessing on training data]
    D --> E[Train model]
    E --> F[Predict held-out examples]
    F --> G[Evaluate metrics]
```

In the classification examples, the target is a category such as heart-disease
status, survival, Iris species, or student-performance level. The insurance
example predicts a numeric charge. The unsupervised example has no target labels
for clustering: it groups generated observations by their feature values.

## Setup

Use Python 3.10 or later. From the repository root, create and activate a virtual
environment:

```bash
python -m venv .venv
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the libraries used by the scripts:

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib seaborn scikit-learn scipy xgboost
```

TensorFlow is only used for the optional neural-network section in
[`student-success-predictor.py`](./student-success-predictor.py). Install a
TensorFlow build compatible with your operating system and Python version if
you want to run that section; without it, the script reports that the optional
model is skipped.

## Run a project

Run commands from the repository root, not from another working directory:

```bash
python project-1.py
python project-2.py
python student-success-predictor.py
python gridsearchcv.py
python titanic.py
python NLP.py
python unsupervised.py
python statistics-.py
```

The scripts are standalone and do not accept command-line arguments. Most
results are printed in the terminal. [`unsupervised.py`](./unsupervised.py)
displays a plot at the end; plotting behavior depends on your local
Matplotlib backend.

## Data files

| File | Description |
|---|---|
| [`insurance_.csv`](./insurance_.csv) | Insurance records with age, sex, BMI, number of children, smoking status, region, and charges |
| [`heart.csv`](./heart.csv) | Heart-disease records with clinical and exercise-related features and a `HeartDisease` target |
| [`student.csv`](./student.csv) | Student identifiers, attendance, study hours, prior/final marks, absences, assignment completion, and a `Performance` label |
| [`iris`](./iris) | Local Iris-format CSV with four flower measurements and species labels; [`gridsearchcv.py`](./gridsearchcv.py) currently loads Seaborn's Iris copy instead |
| [`titanic`](./titanic) | Local Titanic-format CSV; [`titanic.py`](./titanic.py) currently loads Seaborn's Titanic copy instead |
| [`train.txt`](./train.txt) | Emotion-labelled text rows separated by semicolons; consumed by [`NLP.py`](./NLP.py) |

The Titanic and Iris scripts use `seaborn.load_dataset`, which may need internet
access the first time the dataset is fetched. The local `iris` and `titanic`
files are included, but those two scripts do not currently read them.

## Notes and limitations

- **Relative paths:** Run scripts from this folder. For example,
  [`project-1.py`](./project-1.py) reads `insurance_.csv` by its relative
  filename.
- **NLP is preprocessing only:** [`NLP.py`](./NLP.py) cleans text and maps
  emotion labels to integers; it does not train or evaluate a text classifier.
- **Starter file:** [`student-performance_predictor.py`](./student-performance_predictor.py)
  is currently a scaffold and produces no prediction.
- **Educational evaluation:** Results depend on the dataset, split, random
  seed, and preprocessing. Compare metrics on held-out data and avoid treating
  a single score as proof of real-world performance.
- **Preprocessing matters:** Fit transformations such as scalers on training
  data and apply the fitted transformation to validation/test data. Review each
  script before interpreting its score or adapting it for a real use case.
- **No saved model artifacts:** The scripts demonstrate fitting and evaluation
  in-process; they do not provide a reusable model API or persist trained
  models.
- **Data handling:** The bundled datasets are used locally by the relevant
  scripts. The Iris and Titanic examples may fetch Seaborn's copies when they
  are not already cached.

## Repository layout

```text
.
├── NLP.py
├── gridsearchcv.py
├── heart.csv
├── insurance_.csv
├── iris
├── project-1.py
├── project-2.py
├── statistics-.py
├── student-performance_predictor.py
├── student-success-predictor.py
├── student.csv
├── titanic
├── titanic.py
├── train.txt
└── unsupervised.py
```