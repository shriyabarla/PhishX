import os
import warnings
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from feature_extractor import extract_features, get_feature_names
from blocklist import is_blocked, add_to_blocklist

warnings.filterwarnings('ignore')

app = Flask(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_PATH     = 'model/ensemble_model.pkl'
THRESHOLD_PATH = 'model/threshold.pkl'
TFIDF_PATH     = 'model/tfidf_model.pkl'
VECTOR_PATH    = 'model/tfidf_vectorizer.pkl'

# ── Globals ───────────────────────────────────────────────────────────────────
model       = None
tfidf_model = None
vectorizer  = None
threshold   = 0.40


def load_model():
    global model, tfidf_model, vectorizer, threshold

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f'Model not found. Run train_model.py first.')
    model = joblib.load(MODEL_PATH)
    print('Ensemble model loaded.')

    if os.path.exists(THRESHOLD_PATH):
        threshold = joblib.load(THRESHOLD_PATH)
        print(f'Threshold loaded: {threshold}')
    else:
        print(f'Using default threshold: {threshold}')

    if os.path.exists(TFIDF_PATH) and os.path.exists(VECTOR_PATH):
        tfidf_model = joblib.load(TFIDF_PATH)
        vectorizer  = joblib.load(VECTOR_PATH)
        print('TF-IDF model loaded.')
    else:
        print('TF-IDF model not found — skipping text scoring.')

    print('All models ready.')


# ── Auto-block ────────────────────────────────────────────────────────────────

def auto_block(url):
    try:
        from urllib.parse import urlparse
        hostname = urlparse(url if url.startswith('http') else 'http://' + url).hostname or ''
        hostname = hostname.lower().replace('www.', '')
        if not hostname:
            return

        add_to_blocklist(hostname)

        blocklist_path = os.path.join(os.path.dirname(__file__), 'blocklist.py')
        with open(blocklist_path, 'r') as f:
            content = f.read()

        if f"'{hostname}'" in content:
            return

        new_entry = f"    '{hostname}',\n"
        content   = content.replace(
            '# ── Add more here as you find them ────────────────────────────\n',
            f'# ── Add more here as you find them ────────────────────────────\n{new_entry}'
        )
        with open(blocklist_path, 'w') as f:
            f.write(content)
        print(f'Auto-blocked: {hostname}')

    except Exception as e:
        print(f'Auto-block failed: {e}')


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'url' not in data:
        return jsonify({'error': 'Missing "url" field'}), 400

    url = data['url'].strip()
    if not url:
        return jsonify({'error': 'URL cannot be empty'}), 400

    # Layer 1 — Blocklist
    blocked  = is_blocked(url)
    gsb_note = blocked['reason'] if blocked['blocked'] else 'Not in blocklist'

    # Layer 2 — Extract features
    features      = list(extract_features(url))
    feature_names = list(get_feature_names())

    # Layer 3 — TF-IDF score appended as extra feature
    if tfidf_model is not None and vectorizer is not None:
        X_text    = vectorizer.transform([url])
        prob_text = float(tfidf_model.predict_proba(X_text)[0][1])
        features.append(prob_text)
        feature_names.append('tfidf_score')

    features_dict = dict(zip(feature_names, features))

    # Layer 4 — Ensemble prediction
    X_df          = pd.DataFrame([features], columns=feature_names)
    probabilities = model.predict_proba(X_df)[0]
    prob_phishing = float(probabilities[1])
    url_score     = int(prob_phishing * 100)

    # Verdict
    if blocked['blocked']:
        verdict     = 'phishing'
        final_score = max(url_score, 95)
    elif prob_phishing >= threshold:
        verdict     = 'phishing'
        final_score = url_score
        auto_block(url)
    elif prob_phishing >= threshold - 0.15:
        verdict     = 'suspicious'
        final_score = url_score
    else:
        verdict     = 'safe'
        final_score = url_score

    return jsonify({
        'verdict':    verdict,
        'risk_score': final_score,
        'url_score':  url_score,
        'gsb_note':   gsb_note,
        'features':   features_dict,
        'url':        url,
    })


@app.route('/report', methods=['POST'])
def report():
    data   = request.get_json()
    domain = data.get('domain', '').strip()
    if not domain:
        return jsonify({'error': 'Missing domain'}), 400
    return jsonify({'message': add_to_blocklist(domain)})


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status':    'ok',
        'model':     model is not None,
        'threshold': threshold,
        'features':  get_feature_names(),
    })


# ── Start ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    load_model()
    print('Starting Flask server at http://127.0.0.1:5000')
    app.run(debug=True, port=5000)