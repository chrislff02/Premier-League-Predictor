# Premier League Match Predictor

A machine learning project that uses historical English Premier League match data to predict the outcome of future matches.

The model uses a **Random Forest Classifier** and features based on recent team form, goals scored, goals conceded, team strength, and differences between the two teams.

## Project Overview

The goal of this project is to use historical Premier League results to build a model capable of predicting three possible match outcomes:

- Home Win
- Draw
- Away Win

Historical match data is downloaded from [Football-Data.co.uk](https://www.football-data.co.uk/).

## Dataset

The project uses Premier League match data from:

- 2022–23
- 2023–24
- 2024–25
- 2025–26

The seasons are used differently during model development and final prediction.

### Hyperparameter Tuning

The model is tuned using:

- Training: 2022–23 and 2023–24
- Validation: 2024–25

### Final Evaluation

After selecting the best hyperparameters:

- Training: 2022–23, 2023–24, and 2024–25
- Testing: 2025–26

This keeps the 2025–26 season unseen during hyperparameter tuning and provides a more realistic evaluation of performance on future data.

### Final 2026–27 Model

After evaluation, the final model is retrained using all available completed seasons:

- 2022–23
- 2023–24
- 2024–25
- 2025–26

The resulting model is then used to make predictions for the 2026–27 season.

## Features

The model uses the following features:

- Home team strength
- Away team strength
- Home recent form
- Away recent form
- Home average goals scored
- Away average goals scored
- Home average goals conceded
- Away average goals conceded
- Strength difference
- Form difference
- Goals scored difference
- Goals conceded difference

The difference features help the model measure how closely matched two teams are.

## Model

The project uses a `RandomForestClassifier` from Scikit-learn.

Hyperparameter tuning tests combinations of:

- Number of trees
- Maximum tree depth
- Minimum samples required to split
- Minimum samples per leaf
- Maximum features
- Class weighting

The best configuration from the most recent evaluation was:

```text
n_estimators: 400
max_depth: 8
max_features: sqrt
min_samples_leaf: 1
min_samples_split: 2
class_weight: None
```

## Results

On the unseen 2025–26 test season:

- Random Forest accuracy: **46.3%**
- Majority-class baseline accuracy: **42.6%**
- Improvement over baseline: **+3.7 percentage points**

The model performs better than simply predicting the most common match result for every game.

## Limitations

The largest current limitation is predicting draws.

Although the model performs better than the baseline overall, draw recall remains low. Future improvements could include additional features, alternative models, probability calibration, or methods designed to better handle multiclass imbalance.

Football results are highly unpredictable, so the predictions produced by this project should be viewed as machine learning estimates rather than guaranteed outcomes.

## Visualizations

The program generates interactive Plotly visualizations including:

- Confusion matrix for model evaluation
- Feature importance for the final model
- Match prediction probabilities

## Installation

Clone or download the repository, then install the required Python packages:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the program with:

```bash
python pl_predictor.py
```

To predict a different match, change the teams near the bottom of `pl_predictor.py`:

```python
home_team = "Arsenal"
away_team = "Liverpool"
```

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Plotly
- Requests
- Random Forest Classification

## Data Source

Premier League historical match data is provided by Football-Data.co.uk.
