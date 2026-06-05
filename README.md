# Traffic Demand Prediction

## Overview

This project focuses on predicting traffic demand using geographical, temporal, road infrastructure, vehicle restriction, and weather-related information. The solution was developed as part of the Gridlock Hackathon and uses machine learning with extensive feature engineering to improve prediction accuracy.

---

## Problem Statement

The objective is to predict traffic demand for a given location and time using features such as:

- Geohash (location)
- Day
- Timestamp
- Road Type
- Number of Lanes
- Large Vehicle Restrictions
- Landmarks
- Temperature
- Weather Conditions

Target Variable:

- `demand`

---

## Dataset Features

| Feature | Description |
|----------|-------------|
| geohash | Encoded geographical location |
| day | Day identifier |
| timestamp | Time of observation |
| RoadType | Type of road |
| NumberofLanes | Number of lanes available |
| LargeVehicles | Whether large vehicles are allowed |
| Landmarks | Presence of nearby landmarks |
| Temperature | Recorded temperature |
| Weather | Weather condition |
| demand | Target variable |

---

## Data Preprocessing

### Missing Value Handling

The dataset contained missing values in several columns.

Approach used:

- RoadType → Replaced with `"Unknown"`
- Weather → Replaced with `"Unknown"`
- Temperature → Median Imputation

This ensured that all rows were retained while maintaining data consistency.

---

## Exploratory Data Analysis

The following analyses were performed:

- Missing value analysis
- Feature distribution analysis
- Category frequency analysis
- Correlation analysis
- Demand trends across:
  - RoadType
  - NumberofLanes
  - LargeVehicles
  - Weather Conditions
  - Time of Day

Feature importance analysis was also conducted after model training.

---

## Feature Engineering

### Time-Based Features

Timestamp was decomposed into:

- hour
- minute
- quarter

### Time Period Indicators

Additional indicators were created:

- is_morning
- is_afternoon
- is_evening

### Cyclic Time Encoding

Since time follows a cyclic pattern, the following features were introduced:

- hour_sin
- hour_cos

These features help the model learn daily traffic cycles more effectively.

### Geographical Features

#### geo_freq

Frequency of occurrence of each geohash within the dataset.

Purpose:

- Captures location importance and activity level.

#### geo_hour

Interaction feature combining:

```python
geo_hour = geohash + "_" + hour
```

Purpose:

- Captures location-specific traffic patterns at different times of the day.

---

## Model Selection

### CatBoost Regressor

CatBoost was selected because:

- Native support for categorical features
- Strong performance on structured tabular datasets
- Minimal preprocessing requirements
- Effective handling of high-cardinality features such as geohash

---

## Model Configuration

```python
CatBoostRegressor(
    iterations=5000,
    depth=8,
    learning_rate=0.03,
    loss_function="RMSE",
    random_state=42,
    early_stopping_rounds=300
)
```

### Categorical Features

- geohash
- RoadType
- LargeVehicles
- Landmarks
- Weather
- geo_hour

---

## Evaluation

### Validation Strategy

- Train-validation split using Scikit-Learn
- Evaluation Metric: R² Score

### Best Validation Performance

- R² Score ≈ 0.948

The final model demonstrated strong predictive capability through a combination of location-based and temporal feature engineering.

---

## Technologies Used

### Programming Language

- Python

### Libraries

- Pandas
- NumPy
- Scikit-Learn
- CatBoost
- Matplotlib
- Seaborn

### Development Environment

- Jupyter Notebook

---

## Repository Structure

```text
traffic-demand-prediction/
│
├── Traffic_Demand_Prediction.ipynb
├── README.md
└── requirements.txt
```

---

## Key Findings

- RoadType was the most influential feature.
- Geohash-based features significantly improved performance.
- Cyclic time encoding improved temporal pattern recognition.
- Location-time interaction features provided additional predictive power.
- CatBoost effectively handled categorical variables without extensive encoding.

---

## Conclusion

The final solution combines exploratory data analysis, feature engineering, and gradient boosting using CatBoost to accurately predict traffic demand. The project demonstrates how temporal and geospatial information can be leveraged to build effective predictive models for transportation-related applications.

---

### Note

Dataset files are not included in this repository. Please obtain the dataset from the official hackathon platform if available.
