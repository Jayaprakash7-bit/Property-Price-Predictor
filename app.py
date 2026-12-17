import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title='Property Price Predictor', page_icon='🏠', layout='centered'
)

if not os.path.exists('house_model.pkl'):
  st.error(
      "Model file 'house_model.pkl' not found! Please run 'python model.py' first."
  )
  st.stop()

saved_data = joblib.load('house_model.pkl')
house_model = saved_data['house_model']
predictive_features = saved_data['predictive_features']
median_price = saved_data['median_price']
default_values = saved_data['default_values']

st.title('🏠 Property Price Predictor')
st.write(
    'Enter property details below to estimate the price per sq. ft. and total '
    'property value in **₹**.'
)

st.divider()

st.subheader('Property Specifications')
col1, col2 = st.columns(2)

with col1:
  house_age = st.slider('Property Age (Years)', 0.0, 45.0, 12.0, step=0.5)
  station_dist_km = st.slider(
      'Distance to Nearest Metro / Station (km)', 0.05, 6.5, 0.8, step=0.05
  )

with col2:
  convenience_stores = st.slider('Nearby Convenience Stores', 0, 10, 4)
  area_sqft = st.number_input(
      'Total Property Area (sq. ft.)', 300, 10000, 1200, step=50
  )

# Start with median values for all 6 columns, then update the 3 user inputs
input_dict = default_values.copy()
input_dict['X4 number of convenience stores'] = convenience_stores
input_dict['X3 distance to the nearest MRT station'] = station_dist_km * 1000
input_dict['X2 house age'] = house_age

input_df = pd.DataFrame([input_dict])[predictive_features]

if st.button('Estimate Property Price', type='primary', use_container_width=True):
  raw_pred = max(5.0, house_model.predict(input_df)[0])

  price_per_sqft_inr = raw_pred * 150
  total_price_lakhs = (price_per_sqft_inr * area_sqft) / 100000
  tier = 'Premium Property' if raw_pred > median_price else 'Affordable Property'

  st.divider()
  res1, res2, res3 = st.columns(3)
  res1.metric('Rate / sq. ft.', f'₹ {price_per_sqft_inr:,.0f}')
  res2.metric('Estimated Total Price', f'₹ {total_price_lakhs:.2f} Lakhs')
  res3.metric('Property Tier', tier)