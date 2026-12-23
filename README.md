# Sarshri-square-one
Square One Recruitment Challenge – Chess Elo Prediction
# ♟️ Chess Player Elo Prediction
### Square One Recruitment Challenge — Task 1

**Candidate:** Sarthak Shrivastava 
**Roll Number:** 260150050  
**Institute:** IIT Guwahati

---

## 1. Project Overview

This project focuses on predicting the Elo ratings of both White and Black players using chess game metadata and move sequences.

The dataset contains real-world online chess games, including UCI/SAN move sequences, time controls, game outcomes, and player ratings in the training data.

The objective was to build a machine learning pipeline capable of identifying patterns in chess gameplay that correlate with player strength.

The evaluation metric is Mean Absolute Error (MAE), with lower values indicating better predictions.

## 2. Repository Structure

```text
Sarshri-square-one
│
├── task1/
│   ├── solution.ipynb
│   ├── project_code.py
│   ├── submission.csv
│   └── requirements.txt
│
└── README.md
```

### File descriptions

- **solution.ipynb:** The final submission notebook. It contains the finalized EDA, preprocessing, feature engineering, model training, validation, and prediction-generation pipeline. This is the primary implementation intended to reproduce the submitted predictions.

- **project_code.py:** Experimental development file used throughout the project. It contains various approaches, feature engineering experiments, model architectures, hyperparameter configurations, and ensemble experiments. It served as an experimental workspace rather than the final submission pipeline.

- **elo.ipynb:** Another Experimental file used to test and train lightgbm models and xgboost models. Also used for analysis of features and error.


- **submission.csv:** Final predictions for White and Black players in the required Kaggle submission format.

- **requirements.txt:** Python dependencies needed to reproduce the project.

## 3. Exploratory Data Analysis and Data Cleaning

The initial dataset contained several real-world data quality issues.

The following aspects were investigated:

- Inconsistent data types and formatting.
- Missing values and disguised null values.
- Completely duplicated records.
- Duplicate game IDs with inconsistent information.
- Invalid and extreme Elo ratings.
- Inconsistent chess result representations.
- Variations in time-control formatting.
- Missing or unreliable move counts.
- Relationships between game characteristics and player ratings.

### Data cleaning and preprocessing

The following operations were explored and incorporated into the preprocessing workflow:

1. Normalization of chess results.
2. Conversion and validation of Elo ratings.
3. Removal of invalid and unusable target observations.
4. Deduplication by game ID.
5. Investigation of Elo outliers using IQR-based methods.
6. Reconstruction of missing move counts from UCI sequences.
7. Recovery of missing game results using chess-board replay where possible.
8. Normalization of time-control categories.
9. Handling of missing and infinite feature values.

The final cleaned dataset used in the saved modelling workflow contained approximately 143,417 game records.

## 4. Feature Engineering

Feature engineering was one of the most important parts of this project.

The goal was to extract information about gameplay quality, tactical activity, opening preparation, and positional characteristics directly from chess move sequences.

### 4.1 Material and Piece Features

- Average material advantage.
- Maximum and minimum material advantage.
- Final material count.
- Material imbalance.
- Individual piece counts and values.
- Material loss and material-loss differences.
- Material changes throughout the game.

### 4.2 Game Phase Features

- Opening percentage.
- Middlegame percentage.
- Endgame percentage.
- Total move count.
- Game-length statistics.

### 4.3 Tactical Features

- Number of checks.
- Checks per move.
- Checkmate occurrence.
- Checkmate move and player information.
- Castling occurrence and move information.
- Hanging-piece statistics.
- Average and maximum hanging material.
- Tactical material-loss statistics.
- Missed-mate features.

### 4.4 Positional and Piece Activity Features

- Average piece advancement.
- Piece mobility.
- White and Black piece activity.
- Pawn structure characteristics.
- Piece development information.

### 4.5 Opening Features

Several representations of opening sequences were investigated:

- Four-ply opening prefixes.
- Eight-ply opening sequences.
- Opening frequency.
- Log-transformed opening frequency.
- Text-based opening representations.
- TF-IDF vectorization.
- Dimensionality reduction using Truncated SVD.

### 4.6 Time-Control Features

Time-control information was normalized and represented using:

- Rapid, Classical and Unknown categories.
- One-hot encoded time-control categories.
- Initial time and increment information.
- Derived time-control statistics.

## 5. Model Development and Experimentation

Multiple model architectures and modelling strategies were explored.

### 5.1 LightGBM

LightGBM was one of the primary modelling approaches.

Experiments included:

- Incremental feature engineering.
- Hyperparameter tuning using Optuna.
- L1 regression objectives.
- Learning-rate optimization.
- Tree-depth and leaf-count optimization.
- Feature subsampling.
- Regularization.
- Separate White and Black regression models.

### 5.2 XGBoost

XGBoost was explored as an alternative gradient-boosting model.

It was evaluated against LightGBM, and its predictions were ultimately combined with LightGBM through weighted ensembling.

### 5.3 Random Forest

Random Forest regression was investigated as an alternative tree-based approach and benchmark against gradient boosting.

### 5.4 Separate White and Black Models

An important development was moving from predicting the average player rating (`mean_elo`) to predicting White and Black Elo ratings independently.

This allowed the models to learn potentially different rating-related patterns for each player.

Different feature representations and time-control encodings were explored with the two separate models.

### 5.5 GRU-Based Sequence Modelling

A GRU-based neural network was explored to investigate the predictive value of sequential chess information.

The approach involved:

- Encoding move sequences.
- Extracting board-state features.
- Learning sequential representations.
- Combining sequence-derived predictions with tabular models.

GPU training and memory optimization were also investigated.

### 5.6 Ensemble Learning and Stacking

Several ensemble strategies were explored:

- Weighted LightGBM-XGBoost averaging.
- LightGBM-GRU averaging.
- Out-of-fold prediction generation.
- Stacking using a LightGBM meta-model.
- Three-model ensemble experiments.

### 5.7 Additional Experimental Approaches

Other approaches investigated during development included:

- Elo-range specialist models.
- Hard and soft expert routing.
- Multiclass Elo prediction.
- Ordinal regression through threshold-based classification.
- Two-stage residual correction.
- Elo-distribution-based sample weighting.
- CatBoost regression.

Not all experimental approaches were retained in the final submission pipeline.

## 6. Validation Results and Benchmark History

The following table consolidates the historical validation results recorded during development.

**Important:** The early experiments in this section predicted `mean_elo`, defined as the average of White and Black ratings. These results are not directly equivalent to the competition's player-level MAE.

### 6.1 Mean Elo Regression Experiments

| Experiment | Validation MAE |
|---|---:|
| Median prediction baseline | 246.7000 |
| Basic LightGBM (move count and time control) | 244.7572 |
| Initial chess-feature LightGBM | 217.2913 |
| After castling features | 208.0345 |
| After check-related features | 205.0048 |
| After checkmate and result features | 203.0893 |
| After piece and material features | 197.5561 |
| After piece advancement features | 195.8339 |
| Extended material and activity features | 194.8760 |
| Optuna-tuned LightGBM | 192.9302 |
| Base-feature LightGBM experiment | 186.2976 |
| Selected tactical-feature LightGBM | 191.1361 |
| Full 53-feature LightGBM | 185.2440 |
| Tuned LightGBM benchmark | 185.2910 |
| XGBoost benchmark | 184.0468 |
| **Weighted LightGBM-XGBoost ensemble** | **183.9485** |
| Random Forest (500 trees) | 196.7131 |

The weighted LightGBM-XGBoost ensemble used:

- XGBoost weight: 0.78
- LightGBM weight: 0.22

Its validation MAE was 183.948519.

This was the best recorded result from the earlier comparable mean-Elo regression experiments.

### 6.2 Separate White and Black Elo Prediction

Subsequently, the project moved towards the actual competition objective: predicting each player's Elo independently.

Two saved experimental checkpoints contained the following results:

| Model checkpoint | White MAE | Black MAE | Average player MAE |
|---|---:|---:|---:|
| Separate LightGBM models — earlier checkpoint | 175.0570 | 175.1253 | 175.0911 |
| Separate LightGBM models — later checkpoint | 173.831 | 173.597 | **173.714** |

The average player MAE in the final column is calculated as:

\[
MAE_{\text{players}} =
\frac{MAE_{\text{White}}+MAE_{\text{Black}}}{2}
\]

These values are derived from the saved individual White and Black validation scores.

The earlier separate-model experiment also recorded a Mean Elo MAE of 174.3595 when the two predicted ratings were averaged and compared against the actual mean Elo. This is a different evaluation target and should not be confused with the player-level MAE.

The later checkpoint (`checkpoint_173.pkl`) recorded White and Black validation MAEs of 173.831 and 173.597 respectively.

### 6.3 Additional Later Experiments

Some subsequent experiments were performed during model recovery and feature-configuration debugging.

Recorded results included:

| Experiment | Validation MAE |
|---|---:|
| Opening-frequency feature experiment | 185.1500 |
| LightGBM recovery run with feature-order issues | 189.538 |
| XGBoost recovery run with feature-order issues | 191.600 |
| Ensemble recovery run | 190.568 |
| Later tactical-feature LightGBM run | 190.744 |

These experiments involved different configurations or recovery states and should not be treated as directly comparable to the earlier benchmark results.

### Important evaluation distinction

The competition evaluates individual White and Black player predictions, with two prediction rows per game.

Several earlier experiments instead predicted `mean_elo`, representing one average rating per game.

Consequently, the mean-Elo results and separate-player results are reported independently rather than combined into a single ranking.

All values above are validation experiments. They are not claimed to be hidden Kaggle test scores.

The numerical outputs of certain GRU, CatBoost, and stacking experiments were not preserved in the available experiment artifacts, so no unsupported MAE values have been assigned to them.


### 5.5 GRU-Based Sequential Learning

An important direction explored during development was the use of Gated Recurrent Units (GRUs) to learn from the sequential nature of chess games.

Unlike conventional tabular models, a GRU can process ordered sequences and learn temporal dependencies between successive game states.

The motivation was that player strength is not determined solely by isolated game statistics. The progression of a game, the evolution of material balance, and patterns in successive moves can contain additional information about player ability.

The GRU experiments involved:

- Sequential representation of chess games.
- Learning from ordered move and board-state information.
- GPU-accelerated training.
- Memory optimization for long game sequences.
- Validation-based comparison against tabular models.
- Combining sequential predictions with LightGBM predictions.

The standalone GRU achieved a validation MAE of **172.0917**, compared with **173.0476** for LightGBM in the corresponding experiment.

This demonstrated that sequential modelling could extract useful information beyond conventional feature-based regression.

### 5.6 GRU Stacked Over LightGBM

One of the most promising experiments involved combining the GRU with LightGBM.

Rather than treating the two models as interchangeable predictors, the approach investigated how their different representations could complement each other.

LightGBM captured nonlinear relationships across engineered tabular features, while the GRU learned patterns from the sequential structure of chess games.

An important observation was that the prediction errors of the two models had a correlation of approximately **0.78**.

This indicated that although the models shared some predictive patterns, their errors were not identical. Consequently, the GRU could provide additional information that LightGBM alone did not fully capture.

The combination achieved a validation MAE of approximately **164.28**, substantially outperforming either standalone model.

This was one of the strongest indications that combining structurally different learning approaches could improve the prediction pipeline.

The experiment also motivated further investigation into stacking and residual-based learning, with the objective of exploiting complementary model errors.

### 5.7 Ensemble Learning and Stacking

Several ensemble strategies were investigated:

- Weighted LightGBM-XGBoost averaging.
- LightGBM-GRU combinations.
- GRU-based stacking over LightGBM.
- Out-of-fold prediction generation.
- Meta-model training.
- Residual-based correction.
- Three-model ensemble experiments involving LightGBM, GRU, and CatBoost.

The central idea was to exploit the different inductive biases of tree-based and sequence-based models rather than relying on a single architecture.

## Updated Validation Benchmark Table

| Model | Validation MAE |
|---|---:|
| LightGBM | 173.0476 |
| GRU | 172.0917 |
| CatBoost | 174.2890 |
| LightGBM + GRU combined model | **164.2800** |

The LightGBM-GRU combination represented a considerable improvement over the individual models.

**Note:** These results belong to the separate player-rating modelling experiments. They should not be directly compared with the earlier mean-Elo regression benchmarks, which used a different prediction target.

The approximately 0.78 error correlation refers to the relationship between the two models' prediction errors, not the correlation between their raw predictions or their validation MAEs.

Adjusting the parameters of the LightGBM stacked over GRU gave us a very positive result and hence dropping down the MAE in our validation set to 154.4. A significant improvement, indeed. Earlier I felt like training a neural network will not be worth it but using the Universal Approximation Theorem to our benefit ultimately proved useful.


## 7. Validation and Reproducibility

Reproducibility was considered throughout the project.

The workflow involved:

- Fixed random seeds.
- Separate training and validation data.
- Validation-based model evaluation.
- Consistent feature construction.
- Model checkpointing.
- Saved prediction arrays.
- Feature-order verification.
- Experiment metadata and benchmark storage.

The experimental development file preserves many of the approaches investigated during the project.

The final notebook consolidates the implementation used for producing the submitted predictions.

## 8. Final Submission

The final Kaggle submission follows the competition's required format:

```csv
id,elo
13348_white,1320
13348_black,1350
13349_white,1410
13349_black,1380
```

The submission contains:

- Exactly 14,732 prediction rows.
- One prediction for each White and Black player.
- The required `id` and `elo` columns.
- The exact row order specified by `sample_submission.csv`.

## 9. Conclusion

This project involved an iterative exploration of chess-specific feature engineering, machine learning architectures, and ensemble techniques.

The development process progressed from relatively simple metadata-based predictions to detailed chess-position features, separate player-rating models, sequence-based learning, and ensemble experimentation.

The distinction between `project_code.py` and `solution.ipynb` reflects this development process:

- `project_code.py` preserves the experimental work and different approaches investigated.
- `solution.ipynb` is the final, reproducible submission implementation.

The overall objective was not just to optimize a validation metric, but to build a reliable pipeline that extracts meaningful information from chess games and produces valid player-rating predictions.

---

**Square One Recruitment Challenge — Task 1**  
Chess Player Elo Prediction | IIT Guwahati
