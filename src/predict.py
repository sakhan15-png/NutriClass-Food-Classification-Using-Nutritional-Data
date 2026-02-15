
import argparse, json
import numpy as np
from joblib import load
from utils import load_config


def main(cfg_path: str, input_json: str):
    cfg = load_config(cfg_path)
    feats = cfg['project']['features']

    model = load(cfg['paths']['best_model'])
    le = load(cfg['paths']['label_encoder'])

    data = json.loads(input_json)
    x = np.array([[data[f] for f in feats]])
    pred_idx = model.predict(x)[0]
    proba = None
    try:
        proba = model.predict_proba(x)[0]
    except Exception:
        proba = None
    label = le.inverse_transform([pred_idx])[0]

    out = {'prediction': label}
    if proba is not None:
        out['top3'] = [
            {'label': le.classes_[i], 'prob': float(p)} for i, p in sorted(enumerate(proba), key=lambda t: t[1], reverse=True)[:3]
        ]
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--input', required=True, help='JSON string of feature:value pairs')
    args = ap.parse_args()
    main(args.config, args.input)
