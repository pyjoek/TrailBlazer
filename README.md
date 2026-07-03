# Trail Blazer


## Steps
### Import Libs
    import pandas as pd
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split, ross_val_score
    from sklearn.metrics import mean_absolute_error

### Declare Test and Train
    train_df = pd.read_csv('Train.csv')
    test_df = pd.read_csv('Test.csv')

### Feature Engineering
    def feature_engineering(df):
        # Calculate wind speed
        df['wind_speed'] = np.sqrt(df['u_component_of_wind_10m_above_ground']**2 +
                                    df['v_component_of_wind_10m_above_ground']**2)
        # Add other features as needed
        return df

### Redeclare the Train, Test with the updated features
    train_df = feature_engineering(train_df)
    test_df = feature_engineering(test_df)

### Define Target and Feature
        features = ['relative_humidity_2m_above_ground', 'temperature_2m_above_ground', 'wind_speed', 'L3_NO2_NO2_column_number_density', 'L3_O3_O3_column_number_density', 'L3_CO_CO_column_number_density']
        X = train_df[features]
        y = train_df['target']

### Split
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)

### Model Init
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

### Predict and Measure Performance
    preds = model.predict(X_valid)
    print('MAE:', mean_absolute_error(y_valid, preds))

### Predict on Test Data
    X_test = test_df[features]
    test_preds = model.predict(X_test)

### Save to format required
    submission = pd.DataFrame({'Place_ID X Date': test_df['Place_ID X Date'],  'target': test_preds})
    submission.to_csv('submission2.csv', index=False)