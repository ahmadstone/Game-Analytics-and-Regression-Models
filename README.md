## 1. PUBG Player Behavior & Strategy Analysis

**Notebook:** `pubg_player_behavior_analysis.ipynb`

### Overview

Exploratory analysis of over 2.8 million PUBG match records to understand what drives player performance and victory. The study identifies distinct player archetypes, movement patterns, and the key factors that correlate with high win placement.

### Workflow

1. **Data Cleaning** — Handled missing values in `winPlacePerc`, standardized match types (solo/duo/squad), removed outliers in kills and travel distances, and coerced mixed data types.
2. **Feature Engineering** — Created composite metrics:
   - `totalDistance` = walk + ride + swim distance
   - `headshotRate` = headshotKills / kills
   - `itemsUsed` = heals + boosts
3. **Travel Style Analysis** — Classified players as **Walkers** vs **Drivers** based on dominant movement modality and compared win rates.
4. **Player Archetypes** — Defined four behavioral profiles using median thresholds:
   - **Aggressive** — High kills + high damage
   - **Survivalist** — High distance traveled + high item usage
   - **Sorcerer** — Low kills + high item usage + high win rate
   - **Other** — Everyone else
5. **Correlation Analysis** — Heatmap of gameplay variables to identify win predictors.

### Key Findings

- **Drivers** (those who ride more than walk) have a significantly higher average win placement percentile (0.664) compared to Walkers (0.445).
- **Solo matches** show the most consistent high kill counts; squad matches have lower median kills due to team sharing.
- **Damage dealt, total distance, and walk distance** are the strongest positive predictors of high win placement.
- Headshot rate shows near-zero correlation with win placement — precision alone doesn't translate to winning.
- **Sorcerers** (low-kill, high-item users) achieve an average win percentile of **0.693**, far outperforming other players (0.456), suggesting a strategic survivalist playstyle is highly effective.

### Dataset

[PUBG Match Data](https://www.kaggle.com/c/pubg-finish-placement-prediction/data) from Kaggle. Not included in this repo due to size (~1.2 GB).

---

## 2. Islamabad Property Price Prediction

**Notebook:** `islamabad_property_price_prediction.ipynb`

### Overview

A from-scratch implementation of multivariate linear regression using gradient descent to predict property prices in Islamabad, Pakistan. Data was scraped from Zameen.com, a leading real estate platform.

### Workflow

1. **Data Cleaning & Standardization**
   - Parsed area units (Kanal → Marla, 1 Kanal = 20 Marla)
   - Standardized price units (Lakh → Crore, Arab → Crore)
   - Imputed missing bedroom/bathroom values with column means
2. **Feature Engineering** — Used `Area`, `Bedrooms`, and `Bathrooms` as predictors.
3. **Model Implementation** — Built linear regression from scratch with:
   - Gradient descent optimization (learning rate = 0.01, 1000 iterations)
   - Mean Squared Error (MSE) loss tracking
4. **Evaluation** — 80/20 train-test split, evaluated using RMSE and R².

### Key Findings

- **Area (in Marla)** is the dominant predictor of price, carrying the highest coefficient weight (0.825 after standardization).
- Bedrooms and bathrooms have relatively low predictive power when area is already accounted for.
- The model achieved **R² = -0.41** on test data, indicating that a simple linear model struggles with the variance in property prices — likely due to location-specific effects not captured by the three numeric features.
- Loss converges smoothly within ~200 iterations, showing proper gradient descent behavior.

### Dataset

`zameen.csv` — 1,025 property listings from Islamabad scraped from Zameen.com (included in this repo).

---

## Requirements

```
pandas==2.2.2
numpy==1.26.4
matplotlib==3.8.4
seaborn==0.13.2
```
