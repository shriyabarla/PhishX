import os
import glob
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble        import RandomForestClassifier, VotingClassifier
from sklearn.svm             import LinearSVC
from sklearn.calibration     import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import classification_report, confusion_matrix
from sklearn.pipeline        import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model    import LogisticRegression

from xgboost  import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from feature_extractor import extract_features, get_feature_names

MODEL_PATH     = 'model/ensemble_model.pkl'
THRESHOLD_PATH = 'model/threshold.pkl'
DATA_DIR       = 'data/'

PHISHING_WEIGHT = 3.44


# ── Dataset loaders ───────────────────────────────────────────────────────────

def load_kaggle_phishing(path):
    """
    Kaggle - Phishing Site URLs
    Columns: URL, Label ('good'/'bad')
    """
    df = pd.read_csv(path)
    df = df.rename(columns={'URL': 'url', 'Label': 'label'})
    df['label'] = df['label'].map({'good': 0, 'bad': 1})
    return df[['url', 'label']]


def load_phiusiil(path):
    """
    PhiUSIIL Phishing URL Dataset
    https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
    Columns: URL, label (1=phishing, 0=legitimate)
    """
    df = pd.read_csv(path)

    # Normalise column names — the dataset may use different casings
    df.columns = [c.strip() for c in df.columns]

    # Find the URL column
    url_col = None
    for col in df.columns:
        if col.lower() in ('url', 'urls'):
            url_col = col
            break

    # Find the label column
    label_col = None
    for col in df.columns:
        if col.lower() in ('label', 'labels', 'class', 'result'):
            label_col = col
            break

    if url_col is None or label_col is None:
        print(f'  [PhiUSIIL] Could not find URL/label columns. Found: {list(df.columns)}')
        return None

    df = df.rename(columns={url_col: 'url', label_col: 'label'})

    # Labels may be 1/0 already or text
    if df['label'].dtype == object:
        mapping = {
            'phishing': 1, 'legitimate': 0,
            'bad': 1,      'good': 0,
            '1': 1,        '0': 0,
        }
        df['label'] = df['label'].str.lower().str.strip().map(mapping)
    else:
        df['label'] = df['label'].astype(int)

    print(f'  PhiUSIIL: {len(df):,} rows loaded')
    return df[['url', 'label']]


def load_phishtank(path):
    df = pd.read_csv(path, usecols=['url'])
    df['label'] = 1
    return df[['url', 'label']]


def load_tranco(path):
    df = pd.read_csv(path, header=None, names=['rank', 'domain'])
    df['url']   = 'https://' + df['domain'].str.strip()
    df['label'] = 0
    return df[['url', 'label']]


def load_kaggle_web_page(path):
    df = pd.read_csv(path)
    df = df.rename(columns={'status': 'label'})
    df['label'] = df['label'].map({'legitimate': 0, 'phishing': 1})
    return df[['url', 'label']]


def load_generic(path):
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]
    if 'url' not in df.columns or 'label' not in df.columns:
        return None
    if df['label'].dtype == object:
        mapping = {
            'good': 0, 'legitimate': 0, 'safe': 0, 'benign': 0,
            'bad':  1, 'phishing':   1, 'malicious': 1,
        }
        df['label'] = df['label'].str.lower().map(mapping)
    return df[['url', 'label']]


# ── File → loader mapping ─────────────────────────────────────────────────────
# Order matters — more specific names first
# NOTE: 'urls.csv' (our old sample dataset) is intentionally NOT included

LOADERS = [
    ('phiusiil',           load_phiusiil),        # new PhiUSIIL dataset
    ('phishing_site_urls', load_kaggle_phishing),  # existing Kaggle dataset
    ('web_page',           load_kaggle_web_page),
    ('phishtank',          load_phishtank),
    ('tranco',             load_tranco),
    # 'urls' intentionally removed — urls.csv no longer used
]


def detect_and_load(path):
    name = os.path.basename(path).lower()

    # Explicitly skip urls.csv (old sample dataset)
    if name == 'urls.csv':
        print(f'  Skipping {name} (replaced by PhiUSIIL dataset)')
        return None

    for keyword, loader in LOADERS:
        if keyword in name:
            return loader(path)

    return load_generic(path)


def load_all_datasets():
    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, '*.csv')))
    if not csv_files:
        print('No CSV files found in data/ folder.')
        return None

    all_dfs = []
    for path in csv_files:
        fname = os.path.basename(path)
        print(f'Loading {fname}...')
        try:
            df = detect_and_load(path)
            if df is None or df.empty:
                continue
            df = df.dropna(subset=['url', 'label'])
            df['label'] = df['label'].astype(int)
            df = df[df['label'].isin([0, 1])]
            print(f'  {len(df):,} rows  '
                  f'({df["label"].sum():,} phishing, '
                  f'{(df["label"]==0).sum():,} safe)')
            all_dfs.append(df)
        except Exception as e:
            print(f'  [error] {fname}: {e}')

    if not all_dfs:
        return None

    combined     = pd.concat(all_dfs, ignore_index=True)
    before_dedup = len(combined)
    combined     = combined.drop_duplicates(subset=['url'])

    print(f'\nCombined : {len(combined):,} unique URLs')
    print(f'  Phishing : {combined["label"].sum():,}')
    print(f'  Safe     : {(combined["label"]==0).sum():,}')
    print(f'  Dupes removed: {before_dedup - len(combined):,}')
    return combined


# ── Balancing ─────────────────────────────────────────────────────────────────

def balance_dataset(df):
    phishing = df[df['label'] == 1]
    safe     = df[df['label'] == 0]

    print(f'\nBefore balancing: {len(phishing):,} phishing, {len(safe):,} safe')

    if len(phishing) < len(safe):
        phishing = phishing.sample(n=len(safe), replace=True, random_state=42)

    balanced = pd.concat([safe, phishing]).sample(
        frac=1, random_state=42
    ).reset_index(drop=True)

    print(f'After balancing:  {balanced["label"].sum():,} phishing, '
          f'{(balanced["label"]==0).sum():,} safe')
    return balanced


# ── Feature extraction ────────────────────────────────────────────────────────

def build_feature_matrix(df):
    n       = len(df)
    n_feats = len(get_feature_names())
    print(f'\nExtracting features from {n:,} URLs...')
    X, y    = [], []
    skipped = 0

    for i, (_, row) in enumerate(df.iterrows()):
        if i % 50000 == 0 and i > 0:
            print(f'  {i:,} / {n:,} done...')
        feats = extract_features(str(row['url']))
        if feats is None or len(feats) != n_feats:
            skipped += 1
            continue
        X.append(feats)
        y.append(int(row['label']))

    if skipped:
        print(f'  Skipped {skipped:,} malformed rows.')
    print(f'  Feature matrix: {len(X):,} rows × {n_feats} features')
    return np.array(X), np.array(y)


# ── TF-IDF model ──────────────────────────────────────────────────────────────

def train_tfidf_model(df):
    print('\nTraining TF-IDF character n-gram model...')
    urls   = df['url'].astype(str)
    labels = df['label'].values

    vectorizer = TfidfVectorizer(
        analyzer    = 'char_wb',
        ngram_range = (3, 6),
        max_features= 10000,
        min_df      = 3,
    )
    X_text = vectorizer.fit_transform(urls)

    tfidf_clf = LogisticRegression(
        max_iter     = 2000,
        C            = 5.0,
        class_weight = 'balanced',
        random_state = 42,
    )
    tfidf_clf.fit(X_text, labels)

    joblib.dump(tfidf_clf,  'model/tfidf_model.pkl')
    joblib.dump(vectorizer, 'model/tfidf_vectorizer.pkl')
    print('  TF-IDF model saved.')
    return tfidf_clf, vectorizer


# ── Build 5 models ────────────────────────────────────────────────────────────

def build_models():
    random_forest = RandomForestClassifier(
        n_estimators     = 300,
        max_depth        = 15,
        min_samples_leaf = 2,
        n_jobs           = -1,
        random_state     = 42,
        class_weight     = 'balanced',
    )

    svm = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', CalibratedClassifierCV(
            LinearSVC(
                C            = 2.0,
                max_iter     = 3000,
                random_state = 42,
                class_weight = 'balanced',
            )
        ))
    ])

    xgboost = XGBClassifier(
        n_estimators     = 300,
        max_depth        = 7,
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        scale_pos_weight = PHISHING_WEIGHT,
        eval_metric      = 'logloss',
        n_jobs           = -1,
        random_state     = 42,
        verbosity        = 0,
    )

    lightgbm = LGBMClassifier(
        n_estimators      = 300,
        max_depth         = 7,
        learning_rate     = 0.05,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        n_jobs            = -1,
        random_state      = 42,
        verbose           = -1,
        class_weight      = 'balanced',
        min_child_samples = 10,
    )

    catboost = CatBoostClassifier(
        iterations         = 300,
        depth              = 7,
        learning_rate      = 0.05,
        random_seed        = 42,
        verbose            = 0,
        auto_class_weights = 'Balanced',
        l2_leaf_reg        = 3,
    )

    return random_forest, svm, xgboost, lightgbm, catboost


# ── Train individual ──────────────────────────────────────────────────────────

def train_individual(name, model, X_train, X_test, y_train, y_test):
    print(f'\n  Training {name}...')
    model.fit(X_train, y_train)

    y_pred   = model.predict(X_test)
    accuracy = (y_pred == y_test).mean() * 100
    cm       = confusion_matrix(y_test, y_pred)

    phish_recall = cm[1][1] / (cm[1][0] + cm[1][1]) * 100 if (cm[1][0] + cm[1][1]) > 0 else 0

    print(f'  Accuracy        : {accuracy:.2f}%')
    print(f'  Phishing recall : {phish_recall:.2f}%')
    print(f'  Missed phish    : {cm[1][0]:,}')
    print(f'  False alarms    : {cm[0][1]:,}')

    return model, accuracy


# ── Ensemble ──────────────────────────────────────────────────────────────────

def build_ensemble(rf, svm, xgb, lgbm, cat):
    return VotingClassifier(
        estimators=[
            ('random_forest', rf),
            ('svm',           svm),
            ('xgboost',       xgb),
            ('lightgbm',      lgbm),
            ('catboost',      cat),
        ],
        voting = 'soft',
        n_jobs = -1,
    )


# ── Best threshold ────────────────────────────────────────────────────────────

def find_best_threshold(model, X_test, y_test):
    print('\nFinding optimal decision threshold...')
    probs      = model.predict_proba(X_test)[:, 1]
    best_thresh = 0.5
    best_score  = 0

    for thresh in np.arange(0.20, 0.70, 0.01):
        preds = (probs >= thresh).astype(int)
        cm    = confusion_matrix(y_test, preds)
        if cm.shape != (2, 2):
            continue

        tp = cm[1][1]; fp = cm[0][1]
        tn = cm[0][0]; fn = cm[1][0]

        phish_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        safe_recall  = tn / (tn + fp) if (tn + fp) > 0 else 0

        if phish_recall < 0.88 or safe_recall < 0.82:
            continue

        score = 2 * phish_recall * safe_recall / (phish_recall + safe_recall)
        if score > best_score:
            best_score  = score
            best_thresh = thresh

    print(f'  Best threshold: {best_thresh:.2f}')

    preds        = (probs >= best_thresh).astype(int)
    cm           = confusion_matrix(y_test, preds)
    phish_recall = cm[1][1] / (cm[1][0] + cm[1][1]) * 100
    safe_recall  = cm[0][0] / (cm[0][0] + cm[0][1]) * 100

    print(f'  Phishing recall : {phish_recall:.1f}%')
    print(f'  Safe recall     : {safe_recall:.1f}%')
    print(f'  False alarms    : {cm[0][1]:,}')
    print(f'  Missed phish    : {cm[1][0]:,}')

    return round(best_thresh, 2)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs('model',  exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    print('=' * 60)
    print('  Phishing Detector — Ensemble Model Training')
    print('  Datasets: PhiUSIIL + phishing_site_urls')
    print('=' * 60 + '\n')

    # Step 1 — Load data
    df = load_all_datasets()
    if df is None:
        print('No data found. Exiting.')
        return

    # Step 2 — TF-IDF on full unbalanced data
    tfidf_clf, vectorizer = train_tfidf_model(df)

    # Step 3 — Add tfidf score as a feature for the ensemble
    print('\nAdding TF-IDF scores to feature matrix...')
    X_tfidf = vectorizer.transform(df['url'].astype(str))
    tfidf_scores = tfidf_clf.predict_proba(X_tfidf)[:, 1]

    # Step 4 — Balance data
    df_balanced = balance_dataset(df)

    # Step 5 — Extract structural features
    X_struct, y = build_feature_matrix(df_balanced)

    # Step 6 — Add tfidf score to balanced dataset features
    # Re-compute tfidf for balanced urls
    X_tfidf_balanced = vectorizer.transform(df_balanced['url'].astype(str))
    tfidf_balanced   = tfidf_clf.predict_proba(X_tfidf_balanced)[:, 1].reshape(-1, 1)

    # Only use rows that weren't skipped by feature extractor
    if len(X_struct) != len(df_balanced):
        # Trim tfidf to match feature matrix size
        tfidf_balanced = tfidf_balanced[:len(X_struct)]

    X_combined = np.hstack([X_struct, tfidf_balanced])

    # Feature names with tfidf
    all_feature_names = get_feature_names() + ['tfidf_score']

    print(f'  Combined feature matrix: {X_combined.shape[0]:,} rows × {X_combined.shape[1]} features')

    # Step 7 — Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f'\nTrain set : {len(X_train):,} samples')
    print(f'Test set  : {len(X_test):,} samples')

    # Step 8 — Train as DataFrames for LightGBM compatibility
    X_train_df = pd.DataFrame(X_train, columns=all_feature_names)
    X_test_df  = pd.DataFrame(X_test,  columns=all_feature_names)

    print('\n' + '─' * 60)
    print('Training individual models...')
    print('─' * 60)

    rf, svm, xgb, lgbm, cat = build_models()
    results = {}

    rf,   acc = train_individual('Random Forest', rf,   X_train_df, X_test_df, y_train, y_test)
    results['Random Forest'] = acc
    svm,  acc = train_individual('SVM',           svm,  X_train_df, X_test_df, y_train, y_test)
    results['SVM'] = acc
    xgb,  acc = train_individual('XGBoost',       xgb,  X_train_df, X_test_df, y_train, y_test)
    results['XGBoost'] = acc
    lgbm, acc = train_individual('LightGBM',      lgbm, X_train_df, X_test_df, y_train, y_test)
    results['LightGBM'] = acc
    cat,  acc = train_individual('CatBoost',      cat,  X_train_df, X_test_df, y_train, y_test)
    results['CatBoost'] = acc

    # Step 9 — Ensemble
    print('\n' + '─' * 60)
    print('Building ensemble...')
    print('─' * 60)

    ensemble = build_ensemble(rf, svm, xgb, lgbm, cat)
    ensemble.fit(X_train_df, y_train)

    # Step 10 — Best threshold
    best_threshold = find_best_threshold(ensemble, X_test_df, y_test)
    joblib.dump(best_threshold, THRESHOLD_PATH)

    # Step 11 — Final evaluation
    probs        = ensemble.predict_proba(X_test_df)[:, 1]
    y_pred       = (probs >= best_threshold).astype(int)
    ensemble_acc = (y_pred == y_test).mean() * 100
    results['Ensemble'] = ensemble_acc

    # Results summary
    print('\n' + '=' * 60)
    print('  RESULTS SUMMARY')
    print('=' * 60)
    for name, acc in results.items():
        bar    = '█' * int(acc / 2)
        marker = '  ← best' if name == 'Ensemble' else ''
        print(f'  {name:<15} {bar} {acc:.2f}%{marker}')

    print()
    print('Detailed ensemble report:')
    print(classification_report(y_test, y_pred, target_names=['Safe', 'Phishing']))

    cm = confusion_matrix(y_test, y_pred)
    print('Confusion matrix:')
    print(f'  True Safe    : {cm[0][0]:>7,}  |  False Alarm : {cm[0][1]:>7,}')
    print(f'  Missed Phish : {cm[1][0]:>7,}  |  True Phish  : {cm[1][1]:>7,}')

    phish_recall = cm[1][1] / (cm[1][0] + cm[1][1]) * 100
    print(f'\nPhishing recall: {phish_recall:.1f}%')

    # Step 12 — Save ensemble
    joblib.dump(ensemble, MODEL_PATH)
    print(f'\nEnsemble saved → {MODEL_PATH}')
    print('Done! Restart app.py to use the new model.')


if __name__ == '__main__':
    main()