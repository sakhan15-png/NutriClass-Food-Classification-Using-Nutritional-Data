
import argparse, json
import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from utils import load_config


def get_models():
    models = {
        'logreg': (LogisticRegression(max_iter=1000), {
            'clf__C': [0.1, 1, 5]
        }),
        'dt': (DecisionTreeClassifier(), {
            'clf__max_depth': [None, 5, 10]
        }),
        'rf': (RandomForestClassifier(), {
            'clf__n_estimators': [100, 300],
            'clf__max_depth': [None, 10]
        }),
        'knn': (KNeighborsClassifier(), {
            'clf__n_neighbors': [3,5,7]
        }),
        'svm': (SVC(probability=True), {
            'clf__C': [0.5, 1, 5],
            'clf__kernel': ['rbf', 'linear']
        }),
        'gb': (GradientBoostingClassifier(), {
            'clf__n_estimators': [100, 200]
        })
    }
    # Optional xgboost
    try:
        from xgboost import XGBClassifier
        models['xgb'] = (XGBClassifier(learning_rate=0.1, subsample=0.9, colsample_bytree=0.9, eval_metric='mlogloss', use_label_encoder=False), {
            'clf__n_estimators': [200, 400],
            'clf__max_depth': [3, 5]
        })
    except Exception:
        pass
    return models


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    feats = cfg['project']['features']

    train_df = pd.read_csv(cfg['paths']['processed_train'])
    X_train = train_df[feats].values
    y_train = train_df['label'].values

    scaler = load('models/scaler.joblib')

    results = {}
    best_score = -np.inf
    best_model = None

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg['project']['random_state'])

    for name, (clf, grid) in get_models().items():
        pipe = Pipeline([
            ('scaler', scaler),  # use pre-fitted scaler via FunctionTransformer? We'll just ignore; alternatively re-fit scaler again.
            ('clf', clf)
        ])
        # As scaler is pre-fitted, we won't include it in param grid.
        gs = GridSearchCV(pipe, param_grid=grid, scoring='accuracy', cv=cv, n_jobs=-1)
        gs.fit(X_train, y_train)
        results[name] = {
            'best_params': gs.best_params_,
            'best_score': float(gs.best_score_)
        }
        if gs.best_score_ > best_score:
            best_score = gs.best_score_
            best_model = gs.best_estimator_

    dump(best_model, cfg['paths']['best_model'])
    with open(cfg['paths']['metrics_report'], 'w') as f:
        json.dump({'cv_results': results, 'chosen_model': str(best_model)}, f, indent=2)
    print('Training complete. Best model saved:', cfg['paths']['best_model'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    main(args.config)
