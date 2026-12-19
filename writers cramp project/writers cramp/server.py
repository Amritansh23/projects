"""Local Python backend for the Writer's Cramp exploratory ML website.
Run: python server.py
Uses Python's standard-library HTTP server plus the project's pandas/sklearn stack.
"""
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import json
import math
import mimetypes
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'writers_cramp_project_outputs'
BOOK = OUT / 'writers_cramp_FINAL_complete_ML_analysis.xlsx'
CHARTS = OUT / 'charts'
PORT = 8000

FEATURES = [
    'age_of_onset_numeric', 'current_age_numeric', 'duration_since_onset_years',
    'stress_reported_binary', 'prolonged_intensive_writing_binary',
    'stress_and_prolonged_intensive_writing', 'writing_skill_loss_instant_binary',
    'spread_binary', 'other_activity_binary', 'botox_taken_binary',
    'posture_grip_help_binary', 'pain_binary', 'tightness_binary',
    'tremor_shivering_binary', 'twisting_bending_tilting_binary',
    'typing_problem_binary'
]


def clean(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)): return bool(value)
    return value


def records(sheet):
    frame = pd.read_excel(BOOK, sheet_name=sheet)
    return [{str(k): clean(v) for k, v in row.items()} for row in frame.to_dict(orient='records')]


def train_demo_model():
    """Fit the same logistic-regression family-history demo on all labelled rows.
    This is for an interactive technical demonstration, not validated prediction.
    """
    data = pd.read_excel(BOOK, sheet_name='Cleaned_Derived_Data')
    target = 'reported_family_history_binary'
    features = [c for c in FEATURES if c in data.columns]
    x = data[features].copy().dropna(axis=1, how='all')
    features = list(x.columns)
    labelled = data[target].notna()
    x = x.loc[labelled]
    y = data.loc[labelled, target].astype(int)
    if len(y) < 4 or y.nunique() != 2:
        return None, features, int(len(y)), y.value_counts().to_dict()
    model = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=5000))
    ])
    model.fit(x, y)
    return (model, features, int(len(y)), {str(k): int(v) for k, v in y.value_counts().to_dict().items()})


MODEL_INFO = train_demo_model()


def api_summary():
    groups = records('ABC_Group_Summary')
    metrics = records('ML_Classification')
    pca = records('PCA_Explained_Variance')
    cv = records('Cross_Validation')
    bias = records('Bias_Variance')
    reg = records('Regression_Results')
    patterns = records('Key_Observed_Patterns')
    limitations = records('Limitations')
    return {
        'project': {'patients': 11, 'columns': 23, 'sheet': 'Sheet1', 'diagnostic': False},
        'groups': groups, 'models': metrics, 'pca': pca, 'cross_validation': cv,
        'bias_variance': bias, 'regression': reg, 'patterns': patterns,
        'limitations': [r.get('Limitation') for r in limitations],
        'model_demo': {
            'available': MODEL_INFO[0] is not None,
            'target': 'reported_family_history_binary',
            'labelled_records': MODEL_INFO[2], 'class_counts': MODEL_INFO[3],
            'features': MODEL_INFO[1]
        }
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, fmt, *args):
        print('[web]', fmt % args)

    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False, default=clean).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/api/health':
            return self.send_json({'ok': True, 'backend': 'Python', 'model_ready': MODEL_INFO[0] is not None})
        if self.path == '/api/summary':
            try: return self.send_json(api_summary())
            except Exception as exc: return self.send_json({'error': str(exc)}, 500)
        if self.path == '/api/charts':
            files = sorted(p.name for p in CHARTS.glob('*.png'))
            return self.send_json({'charts': files})
        if self.path.startswith('/api/chart/'):
            name = Path(self.path.split('/api/chart/', 1)[1]).name
            path = CHARTS / name
            if path.exists() and path.suffix.lower() == '.png':
                data = path.read_bytes()
                self.send_response(200); self.send_header('Content-Type', 'image/png')
                self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
                return
            return self.send_json({'error': 'Chart not found'}, 404)
        return super().do_GET()

    def do_POST(self):
        if self.path not in ['/api/group', '/api/ml-estimate']:
            return self.send_json({'error': 'Unknown endpoint'}, 404)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            payload = json.loads(self.rfile.read(length) or b'{}')
        except Exception:
            return self.send_json({'error': 'Invalid JSON body'}, 400)

        if self.path == '/api/group':
            try:
                age = float(payload.get('age_of_onset'))
            except (TypeError, ValueError):
                age = None
            family = payload.get('family_history')
            stress = payload.get('stress')
            writing = payload.get('writing')
            if age is not None and age < 25 and family == 'yes':
                group = 'A: Young + Family History'
            elif age is not None and age < 25 and family == 'no' and stress == 'yes' and writing == 'yes':
                group = 'B: Young + No Family History + Stress + Prolonged + Intensive Writing'
            elif age is not None and age >= 40 and family == 'no':
                group = 'C: Older + No Family History'
            else:
                group = 'Other / Unknown'
            return self.send_json({'group': group, 'note': 'Rule-based exploratory grouping only; not an ML prediction or diagnosis.'})

        model, features, n, counts = MODEL_INFO
        if model is None:
            return self.send_json({'error': 'The family-history demonstration model could not be trained from the available labelled records.'}, 503)
        row = {feature: np.nan for feature in features}
        # Inputs are explicitly mapped to the matching derived feature names.
        mapping = {
            'age_of_onset_numeric': 'age_of_onset',
            'current_age_numeric': 'current_age',
            'stress_reported_binary': 'stress',
            'prolonged_intensive_writing_binary': 'writing',
            'writing_skill_loss_instant_binary': 'instant_loss',
            'spread_binary': 'spread', 'other_activity_binary': 'other_activity',
            'botox_taken_binary': 'botox', 'posture_grip_help_binary': 'posture_help',
            'pain_binary': 'pain', 'tightness_binary': 'tightness',
            'tremor_shivering_binary': 'tremor', 'twisting_bending_tilting_binary': 'twisting',
            'typing_problem_binary': 'typing'
        }
        for feature, key in mapping.items():
            if feature in row:
                val = payload.get(key)
                if key in ['age_of_onset', 'current_age']:
                    try: row[feature] = float(val) if val not in [None, ''] else np.nan
                    except (TypeError, ValueError): row[feature] = np.nan
                elif val in ['yes', 'no']:
                    row[feature] = 1 if val == 'yes' else 0
        if 'duration_since_onset_years' in row:
            age, current = row.get('age_of_onset_numeric'), row.get('current_age_numeric')
            if pd.notna(age) and pd.notna(current): row['duration_since_onset_years'] = current - age
        if 'stress_and_prolonged_intensive_writing' in row:
            s, w = row.get('stress_reported_binary'), row.get('prolonged_intensive_writing_binary')
            row['stress_and_prolonged_intensive_writing'] = (s * w) if pd.notna(s) and pd.notna(w) else np.nan
        try:
            frame = pd.DataFrame([row], columns=features)
            probability = float(model.predict_proba(frame)[0, 1])
            prediction = int(model.predict(frame)[0])
            return self.send_json({
                'predicted_label': 'Reported family history: Yes' if prediction == 1 else 'Reported family history: No',
                'probability_yes': probability, 'probability_no': 1.0 - probability,
                'training_records': n, 'class_counts': counts,
                'note': 'Technical demonstration only. The model was fitted on all available labelled records (in-sample), with only a few labelled cases. This output is not a diagnosis, genetic test, causal inference, or validated prediction.'
            })
        except Exception as exc:
            return self.send_json({'error': f'Model inference failed: {exc}'}, 500)


if __name__ == '__main__':
    print("Writer's Cramp research website")
    print(f'Open http://127.0.0.1:{PORT} in your browser.')
    print(f'Family-history ML demo ready: {MODEL_INFO[0] is not None}; labelled records: {MODEL_INFO[2]}')
    print('Press Ctrl+C to stop the server.')
    ThreadingHTTPServer(('127.0.0.1', PORT), Handler).serve_forever()
