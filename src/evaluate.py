
import argparse, json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import load
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from utils import load_config


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    feats = cfg['project']['features']

    test_df = pd.read_csv(cfg['paths']['processed_test'])
    X_test = test_df[feats].values
    y_test = test_df['label'].values

    le = load(cfg['paths']['label_encoder'])
    model = load(cfg['paths']['best_model'])

    y_pred = model.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    pr, rc, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)

    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True, zero_division=0)

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=le.classes_, yticklabels=le.classes_)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix')
    fig.tight_layout()
    fig.savefig(cfg['paths']['confusion_matrix_img'])

    # Save metrics
    metrics = {
        'accuracy': acc,
        'precision_macro': float(pr),
        'recall_macro': float(rc),
        'f1_macro': float(f1),
        'per_class': report
    }
    with open(cfg['paths']['metrics_report'], 'w') as f:
        json.dump(metrics, f, indent=2)
    print('Evaluation complete. Metrics saved to', cfg['paths']['metrics_report'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    main(args.config)
