# TO RUN THE CODE REMEMBER
# cd ~/Projects/PremierLeaguePredictor
# source ../.venv/bin/activate
# python pl_predictor.py

# TO STOP RUNNNIG IT
# deactivate

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import ParameterGrid
import requests
import warnings
import plotly.express as px
import plotly.graph_objects as go
from io import StringIO

warnings.filterwarnings('ignore')


class PLPredictor:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

        self.match_data = None

        # Will be picked during hyperparameter tuning
        self.best_params = None

        self.feature_columns = [
            'home_team_strength',
            'away_team_strength',
            'home_recent_form',
            'away_recent_form',
            'home_goals_avg',
            'away_goals_avg',
            'home_goals_conceded_avg',
            'away_goals_conceded_avg',
            'strength_difference',
            'form_difference',
            'goals_avg_difference',
            'goals_conceded_difference'
        ]

    def get_football_data(self):
        print("Downloading Premier League data...")

        season_urls = {
            '2022-23': 'https://www.football-data.co.uk/mmz4281/2223/E0.csv',
            '2023-24': 'https://www.football-data.co.uk/mmz4281/2324/E0.csv',
            '2024-25': 'https://www.football-data.co.uk/mmz4281/2425/E0.csv',
            '2025-26': 'https://www.football-data.co.uk/mmz4281/2526/E0.csv'
        }

        all_matches = []

        for season, url in season_urls.items():
            try:
                print(f"  Getting {season} season...")
                response = requests.get(url, timeout=10)
                response.raise_for_status()

                season_data = pd.read_csv(StringIO(response.text))
                clean_data = self.clean_season_data(season_data, season)

                all_matches.append(clean_data)
                print(f"Got {len(clean_data)} matches from {season}")

            except Exception as e:
                print(f"Couldn't get {season} data: {e}")

        if not all_matches:
            print("No data could be loaded")
            return False

        self.match_data = pd.concat(all_matches, ignore_index=True)

        # Makes match dates = real datetime values & sorted chronologically
        self.match_data['date'] = pd.to_datetime(
            self.match_data['date'],
            dayfirst=True,
            errors='coerce'
        )

        self.match_data = (
            self.match_data
            .dropna(subset=['date'])
            .sort_values('date')
            .reset_index(drop=True)
        )

        print(f"Total matches loaded: {len(self.match_data)}")
        return True

    def clean_season_data(self, data, season):
        matches = []

        for _, row in data.iterrows():
            try:
                if pd.isna(row.get('FTHG')) or pd.isna(row.get('FTAG')):
                    continue

                home_team = row.get('HomeTeam', '')
                away_team = row.get('AwayTeam', '')
                home_goals = int(row['FTHG'])
                away_goals = int(row['FTAG'])
                match_date = row.get('Date')

                if home_goals > away_goals:
                    result = 'H'
                elif away_goals > home_goals:
                    result = 'A'
                else:
                    result = 'D'

                matches.append({
                    'season': season,
                    'date': match_date,
                    'home_team': home_team,
                    'away_team': away_team,
                    'home_goals': home_goals,
                    'away_goals': away_goals,
                    'result': result
                })

            except (ValueError, TypeError):
                continue

        return pd.DataFrame(matches)

    def calculate_simple_features(self, data):
        # Data is already sorted by date, but sort it again just to make sure
        enhanced_data = data.copy().sort_values('date').reset_index(drop=True)

        enhanced_data['home_team_strength'] = 50.0
        enhanced_data['away_team_strength'] = 50.0
        enhanced_data['home_recent_form'] = 5.0
        enhanced_data['away_recent_form'] = 5.0
        enhanced_data['home_goals_avg'] = 1.5
        enhanced_data['away_goals_avg'] = 1.5
        enhanced_data['home_goals_conceded_avg'] = 1.5
        enhanced_data['away_goals_conceded_avg'] = 1.5

        for i, match in enhanced_data.iterrows():
            home_team = match['home_team']
            away_team = match['away_team']

            # Only matches BEFORE the current match are used
            home_history = self.get_team_history(
                enhanced_data, home_team, i, games=5
            )
            away_history = self.get_team_history(
                enhanced_data, away_team, i, games=5
            )

            home_stats = self.calculate_team_stats(home_history, home_team)
            away_stats = self.calculate_team_stats(away_history, away_team)

            enhanced_data.loc[i, 'home_team_strength'] = home_stats['strength']
            enhanced_data.loc[i, 'away_team_strength'] = away_stats['strength']
            enhanced_data.loc[i, 'home_recent_form'] = home_stats['form']
            enhanced_data.loc[i, 'away_recent_form'] = away_stats['form']
            enhanced_data.loc[i, 'home_goals_avg'] = home_stats['goals_for']
            enhanced_data.loc[i, 'away_goals_avg'] = away_stats['goals_for']
            enhanced_data.loc[i, 'home_goals_conceded_avg'] = home_stats['goals_against']
            enhanced_data.loc[i, 'away_goals_conceded_avg'] = away_stats['goals_against']

        # --------------------------------------------------
        # DIFFERENCE FEATURES
        # --------------------------------------------------
        # Values close to 0 mean the teams are similar
        # Large positive/negative # = one side has an advantage
        enhanced_data['strength_difference'] = (
            enhanced_data['home_team_strength']
            - enhanced_data['away_team_strength']
        )

        enhanced_data['form_difference'] = (
            enhanced_data['home_recent_form']
            - enhanced_data['away_recent_form']
        )

        enhanced_data['goals_avg_difference'] = (
            enhanced_data['home_goals_avg']
            - enhanced_data['away_goals_avg']
        )

        enhanced_data['goals_conceded_difference'] = (
            enhanced_data['home_goals_conceded_avg']
            - enhanced_data['away_goals_conceded_avg']
        )

        print(f"Features calculated for {len(enhanced_data)} matches")
        return enhanced_data

    def get_team_history(self, data, team, current_match_index, games=5):
        team_matches = data[
            ((data['home_team'] == team) | (data['away_team'] == team)) &
            (data.index < current_match_index)
        ]

        return team_matches.tail(games)

    def calculate_team_stats(self, history, team):
        if len(history) == 0:
            return {
                'strength': 50,
                'form': 5,
                'goals_for': 1.5,
                'goals_against': 1.5
            }

        points = 0
        goals_scored = 0
        goals_conceded = 0

        for _, match in history.iterrows():
            if match['home_team'] == team:
                goals_scored += match['home_goals']
                goals_conceded += match['away_goals']

                if match['result'] == 'H':
                    points += 3
                elif match['result'] == 'D':
                    points += 1

            else:
                goals_scored += match['away_goals']
                goals_conceded += match['home_goals']

                if match['result'] == 'A':
                    points += 3
                elif match['result'] == 'D':
                    points += 1

        num_games = len(history)

        goals_per_game = goals_scored / num_games
        goals_conceded_per_game = goals_conceded / num_games
        strength = (points / num_games) * 20 + 20

        return {
            'strength': min(90, max(10, strength)),
            'form': points,
            'goals_for': goals_per_game,
            'goals_against': goals_conceded_per_game
        }

    def prepare_training_data(self, data):
        X = data[self.feature_columns].copy()
        y = data['result']
        return X, y

    def evaluate_model(self):
        
        # Three-stage machine-learning workflow:
        # 1. Hyperparameter tuning
        #    Train:      2022-23, 2023-24
        #    Validation: 2024-25

        # 2. Final evaluation
        #    Train:      2022-23, 2023-24, 2024-25
        #    Test:       2025-26

        # 3. Later, train_final_model() retrains the selected configuration
        #    on all completed seasons through 2025-26 for 2026-27 predictions

        if self.match_data is None:
            print("No data loaded! Run get_football_data() first.")
            return False

        print("\nCalculating historical features...")
        data_with_features = self.calculate_simple_features(self.match_data)

        # Skipping early rows = almost no previous match history exists
        data_with_features = data_with_features.iloc[50:].reset_index(drop=True)

        tuning_train_seasons = ['2022-23', '2023-24']
        validation_season = '2024-25'
        evaluation_train_seasons = ['2022-23', '2023-24', '2024-25']
        test_season = '2025-26'

        tuning_train_data = data_with_features[
            data_with_features['season'].isin(tuning_train_seasons)
        ].copy()

        validation_data = data_with_features[
            data_with_features['season'] == validation_season
        ].copy()

        evaluation_train_data = data_with_features[
            data_with_features['season'].isin(evaluation_train_seasons)
        ].copy()

        test_data = data_with_features[
            data_with_features['season'] == test_season
        ].copy()

        if (
            len(tuning_train_data) == 0
            or len(validation_data) == 0
            or len(evaluation_train_data) == 0
            or len(test_data) == 0
        ):
            print("Not enough data for tuning/evaluation.")
            return False

        X_tune, y_tune = self.prepare_training_data(tuning_train_data)
        X_val, y_val = self.prepare_training_data(validation_data)
        X_eval_train, y_eval_train = self.prepare_training_data(
            evaluation_train_data
        )
        X_test, y_test = self.prepare_training_data(test_data)

        print("\nHYPERPARAMETER TUNING")
        print("=" * 60)
        print(f"Tuning train seasons: {', '.join(tuning_train_seasons)}")
        print(f"Validation season:    {validation_season}")
        print(f"Tuning matches:       {len(X_tune)}")
        print(f"Validation matches:   {len(X_val)}")

        # A compact grid that's large to be useful without making
        # the script very slow on a laptop
        param_grid = {
            'n_estimators': [200, 400],
            'max_depth': [None, 8, 12],
            'min_samples_split': [2, 10],
            'min_samples_leaf': [1, 5],
            'max_features': ['sqrt'],
            'class_weight': [None, 'balanced']
        }

        candidates = list(ParameterGrid(param_grid))

        print(f"Configurations to test: {len(candidates)}")
        print()

        best_score = -1
        best_draw_recall = -1
        best_params = None

        for i, params in enumerate(candidates, start=1):
            candidate = RandomForestClassifier(
                random_state=42,
                n_jobs=-1,
                **params
            )

            candidate.fit(X_tune, y_tune)

            val_predictions = candidate.predict(X_val)
            val_accuracy = accuracy_score(y_val, val_predictions)

            val_cm = confusion_matrix(
                y_val,
                val_predictions,
                labels=['H', 'D', 'A']
            )

            draw_total = val_cm[1].sum()
            draw_recall = (
                val_cm[1, 1] / draw_total
                if draw_total > 0
                else 0
            )

            print(
                f"{i:>2}/{len(candidates)} | "
                f"accuracy={val_accuracy:.1%} | "
                f"draw recall={draw_recall:.1%} | "
                f"{params}"
            )

            # Picking the highest validation accuracy
            # If tied = prefer better draw recall
            if (
                val_accuracy > best_score
                or (
                    val_accuracy == best_score
                    and draw_recall > best_draw_recall
                )
            ):
                best_score = val_accuracy
                best_draw_recall = draw_recall
                best_params = params.copy()

        self.best_params = best_params

        print("\nBEST HYPERPARAMETERS")
        print("=" * 60)
        for key, value in self.best_params.items():
            print(f"{key}: {value}")
        print(f"Validation accuracy on {validation_season}: {best_score:.1%}")
        print(f"Validation draw recall: {best_draw_recall:.1%}")

        # --------------------------------------------------
        # FINAL MODEL EVALUATION
        # Test the model on 2025-26 Season
        # --------------------------------------------------
        print("\nFINAL EVALUATION")
        print("=" * 60)
        print(
            f"Training seasons: "
            f"{', '.join(evaluation_train_seasons)}"
        )
        print(f"Testing season:   {test_season}")
        print(f"Training matches: {len(X_eval_train)}")
        print(f"Testing matches:  {len(X_test)}")

        self.model = RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
            **self.best_params
        )

        self.model.fit(X_eval_train, y_eval_train)

        predictions = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        # Baseline = always predicts most common training result
        most_common_result = y_eval_train.value_counts().idxmax()
        baseline_predictions = [most_common_result] * len(y_test)
        baseline_accuracy = accuracy_score(y_test, baseline_predictions)

        result_names = {
            'H': 'Home Win',
            'D': 'Draw',
            'A': 'Away Win'
        }

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=['H', 'D', 'A']
        )

        draw_total = cm[1].sum()
        draw_recall = (
            cm[1, 1] / draw_total
            if draw_total > 0
            else 0
        )

        print(f"Random Forest accuracy: {accuracy:.1%}")
        print(f"Draw recall: {draw_recall:.1%}")
        print(
            f"Baseline ({result_names[most_common_result]}) accuracy: "
            f"{baseline_accuracy:.1%}"
        )
        print(
            f"Difference vs baseline: "
            f"{(accuracy - baseline_accuracy):+.1%}"
        )

        cm_df = pd.DataFrame(
            cm,
            index=['Actual Home Win', 'Actual Draw', 'Actual Away Win'],
            columns=[
                'Predicted Home Win',
                'Predicted Draw',
                'Predicted Away Win'
            ]
        )

        print("\nCONFUSION MATRIX")
        print("=" * 60)
        print(cm_df)

        fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=['Home Win', 'Draw', 'Away Win'],
                y=['Home Win', 'Draw', 'Away Win'],
                text=cm,
                texttemplate="%{text}",
                hovertemplate=(
                    "Actual: %{y}<br>"
                    "Predicted: %{x}<br>"
                    "Matches: %{z}<extra></extra>"
                )
            )
        )

        fig.update_layout(
            title=(
                f"Confusion Matrix - {test_season} "
                f"(Tuned Random Forest)"
            ),
            xaxis_title="Predicted Result",
            yaxis_title="Actual Result",
            template="plotly_white"
        )

        fig.show()

        print("\nEvaluation complete.")
        return data_with_features

    def train_final_model(self, data_with_features):
        """
        Train the final model on every completed season through 2025-26.
        This model is then used for 2026-27 predictions.
        """
        if self.best_params is None:
            print("No tuned hyperparameters found.")
            return False

        final_train_seasons = [
            '2022-23',
            '2023-24',
            '2024-25',
            '2025-26'
        ]

        final_data = data_with_features[
            data_with_features['season'].isin(final_train_seasons)
        ].copy()

        if len(final_data) == 0:
            print("No final training data available.")
            return False

        X_all, y_all = self.prepare_training_data(final_data)

        self.model = RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
            **self.best_params
        )

        self.model.fit(X_all, y_all)

        print("\nFINAL PREDICTION MODE")
        print("=" * 60)
        print(f"Training seasons: {', '.join(final_train_seasons)}")
        print(f"Training matches: {len(X_all)}")
        print("Prediction target: 2026-27")
        print("Hyperparameters used:")

        for key, value in self.best_params.items():
            print(f"  {key}: {value}")

        print("Final model is ready for 2026-27 predictions.")

        # Feature Importance for Final Model
        feature_names = X_all.columns
        importance = self.model.feature_importances_

        print("\nFinal model feature importance:")
        for name, imp in sorted(
            zip(feature_names, importance),
            key=lambda x: x[1],
            reverse=True
        ):
            print(f"  {name}: {imp:.3f}")

        feature_importances = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=False)

        fig = px.bar(
            feature_importances,
            x='Importance',
            y='Feature',
            orientation='h',
            title="Feature Importance (Tuned Final 2026-27 Model)",
            text=feature_importances['Importance'].round(3)
        )

        fig.update_traces(textposition="outside")
        fig.update_layout(
            yaxis=dict(autorange="reversed"),
            template="plotly_white"
        )

        fig.show()

        return True

    def predict_match(self, home_team, away_team):
        print(f"\nPREDICTING: {home_team} vs {away_team}")
        print("=" * 50)

        # Get both team's 5 most recent matches from All loaded data
        home_recent = self.match_data[
            (self.match_data['home_team'] == home_team) |
            (self.match_data['away_team'] == home_team)
        ].tail(5)

        away_recent = self.match_data[
            (self.match_data['home_team'] == away_team) |
            (self.match_data['away_team'] == away_team)
        ].tail(5)

        if len(home_recent) == 0:
            print(f"Warning: No recent matches found for {home_team}.")
        if len(away_recent) == 0:
            print(f"Warning: No recent matches found for {away_team}.")

        home_stats = self.calculate_team_stats(home_recent, home_team)
        away_stats = self.calculate_team_stats(away_recent, away_team)

        match_features = pd.DataFrame({
            'home_team_strength': [home_stats['strength']],
            'away_team_strength': [away_stats['strength']],
            'home_recent_form': [home_stats['form']],
            'away_recent_form': [away_stats['form']],
            'home_goals_avg': [home_stats['goals_for']],
            'away_goals_avg': [away_stats['goals_for']],
            'home_goals_conceded_avg': [home_stats['goals_against']],
            'away_goals_conceded_avg': [away_stats['goals_against']],

            'strength_difference': [
                home_stats['strength'] - away_stats['strength']
            ],
            'form_difference': [
                home_stats['form'] - away_stats['form']
            ],
            'goals_avg_difference': [
                home_stats['goals_for'] - away_stats['goals_for']
            ],
            'goals_conceded_difference': [
                home_stats['goals_against'] - away_stats['goals_against']
            ]
        })

        # Rearranging match_features = columns are exactly in this order
        match_features = match_features[self.feature_columns]

        prediction = self.model.predict(match_features)[0]
        probabilities = self.model.predict_proba(match_features)[0]

        results = {
            'H': f'{home_team} Win',
            'D': 'Draw',
            'A': f'{away_team} Win'
        }

        classes = self.model.classes_

        print(f"PREDICTION: {results[prediction]}")
        print("Probabilities:")

        for i, outcome in enumerate(classes):
            prob = probabilities[i]
            print(f"  {results[outcome]}: {prob:.1%}")

        prob_df = pd.DataFrame({
            'Outcome': [results[outcome] for outcome in classes],
            'Probability': probabilities
        })

        fig = px.pie(
            prob_df,
            names='Outcome',
            values='Probability',
            title=f"Prediction Probabilities: {home_team} vs {away_team}"
        )
        fig.show()

        return prediction, probabilities


def main():
    print("Premier League Match Prediction")
    print("=" * 60)

    predictor = PLPredictor()

    if not predictor.get_football_data():
        print("Couldn't get data. Stopping here.")
        return

    # --------------------------------------------------
    # STAGE 1: EVALUATE THE FIRST MODEL
    # Train on 2022-23 through 2024-25.
    # Test on 2025-26.
    # --------------------------------------------------
    data_with_features = predictor.evaluate_model()

    if data_with_features is False:
        print("Couldn't evaluate model. Stopping here.")
        return

    # --------------------------------------------------
    # STAGE 2: TRAIN THE FINAL MODEL
    # Train on 2022-23 through 2025-26.
    # Use this model for 2026-27 predictions.
    # --------------------------------------------------
    if not predictor.train_final_model(data_with_features):
        print("Couldn't train final model. Stopping here.")
        return

    # --------------------------------------------------
    # CHANGE THESE TEAMS FOR A DIFFERENT MATCH
    # --------------------------------------------------
    home_team = 'Arsenal'
    away_team = 'Liverpool'

    print("\n2026-27 MATCH PREDICTION")
    print(f"Match: {home_team} (Home) vs {away_team} (Away)")
    print("-" * 60)

    predictor.predict_match(
        home_team=home_team,
        away_team=away_team
    )

    return predictor


if __name__ == "__main__":
    model = main()