
import argparse
from joblib import dump
import pandas as pd
from utils import load_config, read_data, basic_clean, cap_outliers_iqr, split_and_scale


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    target = cfg['project']['target_col']
    feats = cfg['project']['features']

    df = read_data(cfg['paths']['raw_data'])
    df = basic_clean(df, target, cfg['project'].get('id_cols', []))
    df = cap_outliers_iqr(df, feats)

    # Split & scale
    X_train, X_test, y_train, y_test, Xtr_s, Xte_s, le, scaler = split_and_scale(
        df, feats, target, cfg['project']['test_size'], cfg['project']['random_state']
    )

    # Save processed datasets
    pd.DataFrame(X_train, columns=feats).assign(label=y_train).to_csv(cfg['paths']['processed_train'], index=False)
    pd.DataFrame(X_test, columns=feats).assign(label=y_test).to_csv(cfg['paths']['processed_test'], index=False)

    # Save encoders
    dump(le, cfg['paths']['label_encoder'])
    dump(scaler, 'models/scaler.joblib')
    print('Preprocessing completed. Files saved to data/ and models/.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    main(args.config)
