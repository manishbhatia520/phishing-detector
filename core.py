"""Shared code: URL feature extraction + model training (used by app.py)."""
import re
import ipaddress
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score

DATA = "data/Phishing_Legitimate_full.csv"
SENSITIVE = ["secure", "account", "webscr", "login", "ebayisapi", "signin", "banking", "confirm"]

# Columns of the dataset that can be computed from the URL text alone
URL_FEATURES = ["NumDots", "SubdomainLevel", "PathLevel", "UrlLength", "NumDash", "NumDashInHostname",
                "AtSymbol", "TildeSymbol", "NumUnderscore", "NumPercent", "NumQueryComponents",
                "NumAmpersand", "NumHash", "NumNumericChars", "IpAddress", "HostnameLength",
                "PathLength", "QueryLength", "DoubleSlashInPath", "NumSensitiveWords"]


def normalize(url: str) -> str:
    """Remove any scheme and use http:// (the dataset's URLs are almost all http, so the scheme carries no signal)."""
    url = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", "", url.strip())
    return "http://" + url


def extract_features(url: str) -> dict:
    url = normalize(url)
    p = urlparse(url)
    host, path, query = (p.hostname or ""), p.path, p.query
    try:
        ipaddress.ip_address(host); is_ip = 1
    except ValueError:
        is_ip = 0
    low = url.lower()
    return {
        "NumDots": url.count("."),
        "SubdomainLevel": 0 if is_ip else max(0, len(host.split(".")) - 2),
        "PathLevel": path.count("/"),
        "UrlLength": len(url),
        "NumDash": url.count("-"),
        "NumDashInHostname": host.count("-"),
        "AtSymbol": int("@" in url),
        "TildeSymbol": int("~" in url),
        "NumUnderscore": url.count("_"),
        "NumPercent": url.count("%"),
        "NumQueryComponents": len(query.split("&")) if query else 0,
        "NumAmpersand": url.count("&"),
        "NumHash": url.count("#"),
        "NumNumericChars": sum(ch.isdigit() for ch in url),
        "IpAddress": is_ip,
        "HostnameLength": len(host),
        "PathLength": len(path),
        "QueryLength": len(query),
        "DoubleSlashInPath": int("//" in path),
        "NumSensitiveWords": sum(low.count(w) for w in SENSITIVE),
    }


def load_df(path=DATA):
    df = pd.read_csv(path).drop(columns=["id"], errors="ignore")
    return df.drop(columns=["CLASS_LABEL"]), df["CLASS_LABEL"]      # y: 1 = phishing, 0 = legitimate


def train_url_model(path=DATA):
    X, y = load_df(path)
    X = X[URL_FEATURES]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    m = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    pred = m.predict(X_te)
    return m, {"Accuracy": accuracy_score(y_te, pred) * 100, "Precision": precision_score(y_te, pred) * 100,
               "Recall": recall_score(y_te, pred) * 100}


def train_feature_model(path=DATA, top=10):
    X, y = load_df(path)
    ig = pd.Series(mutual_info_classif(X, y, random_state=42), index=X.columns).sort_values(ascending=False)
    feats = ig.head(top).index.tolist()
    X_tr, X_te, y_tr, y_te = train_test_split(X[feats], y, test_size=0.2, random_state=42, stratify=y)
    m = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    info = {}
    for f in feats:
        v = set(X[f].unique())
        if v <= {0, 1}: info[f] = {"kind": "binary", "default": int(X[f].median())}
        elif v <= {-1, 0, 1}: info[f] = {"kind": "ternary", "default": 0}
        elif np.allclose(X[f], X[f].round()):
            info[f] = {"kind": "int", "min": int(X[f].min()), "max": int(X[f].max()), "default": int(X[f].median())}
        else: info[f] = {"kind": "float", "min": float(X[f].min()), "max": float(X[f].max()), "default": float(X[f].median())}
    te = X_te.assign(y=y_te)
    examples = {"Phishing sample": te[te.y == 1].iloc[0][feats].to_dict(),
                "Legitimate sample": te[te.y == 0].iloc[0][feats].to_dict()}
    return m, feats, info, examples, accuracy_score(y_te, m.predict(X_te)) * 100
