# Property Price Predictor

A small Streamlit app that estimates the price per sq. ft. and the total value of a property in ₹. You move a few sliders, press a button, and it tells you what it thinks the place is worth and whether that counts as "Premium" or "Affordable".

I built this to practice the full loop: get data, train a model, save it, and put a simple interface on top so someone who doesn't code can play with it.

## What it does

You enter:

- Property age (years)
- Distance to the nearest metro / station (km)
- Number of convenience stores nearby
- Total area (sq. ft.)

You get:

- Estimated rate per sq. ft.
- Estimated total price in lakhs
- A tier label: Premium or Affordable, compared with the median price in the dataset

## How it works

The data comes from the UCI **Real Estate Valuation** dataset (414 records). `model.py` downloads it, removes duplicates, and splits it 80/20 for training and testing.

The model is an `ExtraTreesRegressor` with 300 trees, max depth 10 and a minimum of 2 samples per leaf. After training, the script prints MAE, RMSE and R², plus a classification report that checks how well the model separates affordable from premium properties.

Everything the app needs (the model, feature names, median price, default values) is saved into `house_model.pkl`.

## Running it

You need Python 3.9 or newer.

```bash
pip install -r requirements.txt
python model.py
streamlit run app.py
```

Run `model.py` first. If you skip it, the app will show an error saying the model file is missing. The first run needs internet, because the dataset is downloaded from UCI.

## Files

```
house-price/
├── app.py            # Streamlit interface
├── model.py          # trains the model and saves house_model.pkl
├── requirements.txt
└── README.md
```

`requirements.txt`:

```
streamlit
pandas
numpy
scikit-learn
joblib
ucimlrepo
```

## Things to be aware of

- **The prices are not real Indian market values.** The dataset is from Taiwan. I scale the predicted value by 150 to get a rough rupee figure, so the numbers are for demo purposes only.
- **Only three of the six model inputs come from the form.** The dataset also has transaction date, latitude and longitude. The app fills those with dataset medians, so the location effect is basically averaged out.
- **The test score comes from a single split** with a fixed random seed. It's a rough guide, not a guarantee.
- The dataset is small, so don't expect miracles.

## Ideas for later

- Add real location input (latitude / longitude or a map)
- Replace the Taiwan data with an Indian housing dataset
- Compare against other models and use cross-validation
- Deploy on Streamlit Community Cloud

## Built with

Python, Streamlit, pandas, NumPy, scikit-learn, joblib, ucimlrepo

## Data

[UCI Real Estate Valuation dataset](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set)
