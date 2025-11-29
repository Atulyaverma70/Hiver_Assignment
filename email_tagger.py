# -------------------------------------------------------
# Author: Atulya Verma
# Hiver Assignment
# -------------------------------------------------------

import argparse
import os
import json
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from joblib import dump, load


# ---------- Utility Functions ----------
def normalize_customer_id(cid: str) -> str:
    """Normalize customer IDs like 'cust a' → 'CUST_A'"""
    return re.sub(r'[^A-Z0-9_]+', '', cid.upper().replace(' ', '_'))


def normalize_tag(tag: str) -> str:
    """Normalize tag names like 'access issue' → 'access_issue'"""
    t = tag.strip().lower()
    t = t.replace('-', '_').replace(' ', '_')
    return re.sub(r'[^a-z0-9_]+', '', t)


def combine_text(subject: str, body: str) -> str:
    """Combine subject and body into a single text field"""
    return f"{subject.strip()} . {body.strip()}"


# ---------- Rule-based Guardrails ----------

RULES = [
    (lambda t: 'feature request' in t or ('feature' in t and 'request' in t), 'feature_request', 'explicit feature request phrase'),
    (lambda t: any(k in t for k in ['billing', 'invoice', 'charged']), 'billing_error', 'billing vocabulary'),
    (lambda t: any(k in t for k in ['permission denied', 'authorization required', 'unable to access', 'access denied']), 'access_issue', 'auth/access keywords'),
    (lambda t: any(k in t for k in ['automation', 'auto-assign', 'workflow']), 'workflow_issue', 'automation-related wording'),
    (lambda t: any(k in t for k in ['slow', 'delay', 'seconds', 'taking', 'performance']), 'performance', 'performance keywords'),
    (lambda t: 'mail merge' in t, 'mail_merge_issue', 'mail merge mention'),
    (lambda t: 'csat' in t, 'analytics_issue', 'CSAT analytics keyword')
]

ANTI_PATTERNS = [
    (lambda t: ('feature request' in t) and any(k in t for k in ['bug', 'not working', 'broken']),
     'feature_request', 'prefer feature over bug when both appear'),
]

def rule_based_filter(text: str, allowed_tags: set):
    """Apply pattern and anti-pattern rules"""
    t = text.lower()

    # anti-patterns first
    for fn, tag, _ in ANTI_PATTERNS:
        if fn(t) and tag in allowed_tags:
            return tag, 'anti_pattern'

    # positive rules next
    for fn, tag, _ in RULES:
        if fn(t) and tag in allowed_tags:
            return tag, 'pattern'

    return None, None

# ---------- Per-Customer Models ----------
class CustomerModels:
    def __init__(self):
        self.models = {}
        self.allowed_tags = {}

    def train_customer_model(self, cust_df: pd.DataFrame, cust_id: str):
        """Train a model for one specific customer"""
        print(f"[INFO] Training model for {cust_id} with {len(cust_df)} samples")

        X = (cust_df['subject'].fillna('') + ' . ' + cust_df['body'].fillna('')).values
        y = cust_df['tag'].apply(normalize_tag).values

        unique_tags = sorted(set(y.tolist()))
        self.allowed_tags[cust_id] = set(unique_tags)

        model = Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df =1)),
            ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=8))
        ])
        model.fit(X, y)
        self.models[cust_id] = model

        print(f"[DONE] Model trained for {cust_id} with {len(unique_tags)} unique tags\n")

    def predict(self, cust_id: str, subject: str, body: str, threshold: float = 0.6):
        """Predict tag for a given email of a specific customer"""
        cid = normalize_customer_id(cust_id)
        if cid not in self.models:
            raise ValueError(f"No model found for customer {cid}")

        text = combine_text(subject or '', body or '')
        allowed = self.allowed_tags[cid]

        # Apply rule-based guardrails first
        rule_tag, rule_src = rule_based_filter(text, allowed)
        if rule_tag is not None:
            return {'tag': rule_tag, 'source': f'rule:{rule_src}', 'confidence': 0.9}

        # ML model prediction
        model = self.models[cid]
        probs = model.predict_proba([text])[0]
        classes = model.classes_
        idx = int(np.argmax(probs))
        predicted_tag = classes[idx]
        confidence = float(probs[idx])

        # If confidence is too low, flag for manual review
        if confidence < threshold:
            return {'tag': predicted_tag, 'source': 'ml_low_conf', 'confidence': confidence, 'action': 'manual_review'}

        return {'tag': predicted_tag, 'source': 'ml', 'confidence': confidence}

    def save(self, out_dir: str):
        """Save trained models"""
        os.makedirs(out_dir, exist_ok=True)
        dump({'models': self.models, 'allowed_tags': self.allowed_tags},
             os.path.join(out_dir, 'per_customer_models.joblib'))
        print(f"[SAVED] Models saved successfully to {out_dir}")

    @staticmethod
    def load(in_dir: str):
        """Load saved models"""
        obj = load(os.path.join(in_dir, 'per_customer_models.joblib'))
        cm = CustomerModels()
        cm.models = obj['models']
        cm.allowed_tags = obj['allowed_tags']
        print(f"[LOADED] Models loaded from {in_dir}")
        return cm


# ---------- Training / Evaluation ----------
def train_models(dataset_path: str, models_dir: str):
    """Train models for all customers"""
    df = pd.read_csv(dataset_path)
    df['customer_id'] = df['customer_id'].apply(normalize_customer_id)
    df['tag'] = df['tag'].apply(normalize_tag)

    cm = CustomerModels()
    for cust_id, cust_df in df.groupby('customer_id'):
        cm.train_customer_model(cust_df, cust_id)

    cm.save(models_dir)
    print(f"[INFO] All models trained and saved to {models_dir}")
    return cm, df


def evaluate_models(cm: CustomerModels, df: pd.DataFrame):
    """Evaluate model performance per customer"""
    reports = {}
    for cust_id, cust_df in df.groupby('customer_id'):
        y_true = cust_df['tag'].tolist()
        y_pred = []
        for _, row in cust_df.iterrows():
            result = cm.predict(cust_id, row['subject'], row['body'])
            y_pred.append(result['tag'])
        report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
        reports[cust_id] = report
        print(f"\n=== Evaluation Report for {cust_id} ===")
        print(classification_report(y_true, y_pred, zero_division=0))
    return reports


# ---------- Command Line Interface ----------
def main_cli():
    parser = argparse.ArgumentParser(description="Hiver Email Tagging Mini-System (Multi-tenant)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # Train
    p_train = sub.add_parser("train", help="Train per-customer models")
    p_train.add_argument("--data", required=True, help="Path to dataset CSV")
    p_train.add_argument("--out", default="models", help="Directory to save models")

    # Evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate per-customer models")
    p_eval.add_argument("--data", required=True, help="Path to dataset CSV")
    p_eval.add_argument("--models", default="models", help="Directory with saved models")

    # Predict
    p_pred = sub.add_parser("predict", help="Predict a single email")
    p_pred.add_argument("--models", default="models", help="Directory with saved models")
    p_pred.add_argument("--customer", required=True, help="Customer ID (e.g., CUST_A)")
    p_pred.add_argument("--subject", required=True, help="Email subject")
    p_pred.add_argument("--body", required=True, help="Email body")
    p_pred.add_argument("--threshold", type=float, default=0.6, help="Low-confidence threshold")

    args = parser.parse_args()

    if args.cmd == "train":
        train_models(args.data, args.out)

    elif args.cmd == "evaluate":
        cm = CustomerModels.load(args.models)
        df = pd.read_csv(args.data)
        df['customer_id'] = df['customer_id'].apply(normalize_customer_id)
        df['tag'] = df['tag'].apply(normalize_tag)
        evaluate_models(cm, df)

    elif args.cmd == "predict":
        cm = CustomerModels.load(args.models)
        result = cm.predict(args.customer, args.subject, args.body, threshold=args.threshold)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    print("Run `python email_tagger.py --help` for available commands.")
    main_cli()
