import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import (
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

# 1. Fetch & concatenate dataset
real_estate_valuation = fetch_ucirepo(id=477)
x = real_estate_valuation.data.features
y = real_estate_valuation.data.targets

house = pd.concat([x, y], axis=1)
house.drop_duplicates(inplace=True)

# 2. Exact original variable names (using all 6 dataset features)
target_column = 'Y house price of unit area'
target = house[target_column]

predictive_features = list(x.columns)
features = house[predictive_features]

# 3. Train-Test Split
x_train, x_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42
)

# 4. Best Honest Model for This Dataset (ExtraTreesRegressor)
house_model = ExtraTreesRegressor(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=2,
    random_state=42,
)
house_model.fit(x_train, y_train)
y_test_pred = house_model.predict(x_test)

print('--- Real Estate Regression Report ---')
print('MAE :', mean_absolute_error(y_test, y_test_pred))
print('RMSE:', np.sqrt(mean_squared_error(y_test, y_test_pred)))
print('R2  :', r2_score(y_test, y_test_pred))

# 5. Classification Report (Affordable vs. Premium Property)
median_price = float(target.median())
bins = [0, median_price, 200]
labels = ['Affordable', 'Premium']

y_test_class = pd.cut(y_test, bins=bins, labels=labels)
y_pred_class = pd.cut(y_test_pred, bins=bins, labels=labels)

print('\n--- Property Tier Classification Report ---')
print(classification_report(y_test_class, y_pred_class))

# 6. Save trained model and median defaults for frontend
default_values = {col: float(features[col].median()) for col in predictive_features}

joblib.dump(
    {
        'house_model': house_model,
        'predictive_features': predictive_features,
        'median_price': median_price,
        'default_values': default_values,
    },
    'house_model.pkl',
)
print('\nModel saved successfully to house_model.pkl')