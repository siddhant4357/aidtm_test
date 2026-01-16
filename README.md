# Energy Consumption Forecasting

## Problem

Predict energy consumption using 6 years of hourly data from a transmission system operator.

## Approach

### 1. Data Exploration

Analyzed the dataset to find patterns:
- Peak consumption during business hours (10 AM - 6 PM)
- Lower consumption on weekends
- Seasonal variations in summer/winter

### 2. Preprocessing

- Handled missing values using forward-fill
- Removed outliers using IQR method
- Sorted data chronologically

### 3. Feature Engineering

Created features from datetime:
- Time features: hour, day, month, year
- Lag features: previous 1h, 24h, 168h consumption
- Rolling averages: 6h, 12h, 24h windows
- Cyclical encoding for hour/day/month (sin/cos)

Total: 48 features

### 4. Model Selection

Tried Random Forest and XGBoost because:
- Can handle multiple seasonal patterns
- Work well with many features
- Better than ARIMA for this type of data

### 5. Results

| Model | MAE (MWh) | RMSE (MWh) |
|-------|-----------|------------|
| Random Forest | 82.71 | 119.37 |
| XGBoost | 84.65 | 122.25 |

Random Forest performed better, so used it for final predictions.

Most important features:
1. lag_1h (previous hour)
2. lag_24h (same hour yesterday)
3. rolling_mean_24h
4. hour
5. diff_1h

## Visualizations

![EDA](eda_analysis.png)
![Results](model_results.png)

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook energy_forecasting.ipynb
```

## Conclusion

Random Forest with engineered time features gives good predictions (MAE: 82.71 MWh). Past consumption is the strongest predictor of future consumption.
