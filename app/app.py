
import streamlit as st
import numpy as np
from joblib import load
import yaml

st.set_page_config(page_title='NutriClass Demo', page_icon='🥗', layout='centered')

cfg = yaml.safe_load(open('config/config.yaml'))
feats = cfg['project']['features']
model = load(cfg['paths']['best_model'])
le = load(cfg['paths']['label_encoder'])

st.title('NutriClass — Food Classification')

with st.form('form'):
    cols = st.columns(2)
    inputs = {}
    defaults = {
        'calories': 150,
        'protein_g': 10.0,
        'carbs_g': 15.0,
        'fat_g': 5.0,
        'sugar_g': 5.0,
        'fiber_g': 3.0,
        'sodium_mg': 100
    }
    for i, feat in enumerate(feats):
        with cols[i % 2]:
            if feat.endswith('_mg'):
                inputs[feat] = st.number_input(feat, min_value=0, max_value=2000, value=int(defaults.get(feat, 0)), step=1)
            else:
                inputs[feat] = st.number_input(feat, min_value=0.0, max_value=1000.0, value=float(defaults.get(feat, 0.0)))
    submitted = st.form_submit_button('Predict')

if submitted:
    x = np.array([[inputs[f] for f in feats]])
    try:
        proba = model.predict_proba(x)[0]
    except Exception:
        proba = None
    pred_idx = model.predict(x)[0]
    label = le.inverse_transform([pred_idx])[0]

    st.success(f'Prediction: **{label}**')
    if proba is not None:
        import pandas as pd
        top = sorted([(le.classes_[i], float(p)) for i, p in enumerate(proba)], key=lambda t: t[1], reverse=True)[:5]
        st.write('Top probabilities:')
        st.dataframe(pd.DataFrame(top, columns=['food_name','probability']))

st.caption('Tip: Run `data_prep.py`, `train.py`, and `evaluate.py` once before using the app to create the model.')
