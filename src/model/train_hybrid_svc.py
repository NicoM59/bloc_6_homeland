from pathlib import Path
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "clean" / "mental_health_detection_clean.csv"
OUT_PATH = PROJECT_ROOT / "models" / "hybrid_svc_model.joblib"

df = pd.read_csv(DATA_PATH).dropna()
target_col = "category" if "category" in df.columns else df.columns[-1]
text_col = max(
    [c for c in df.columns if c != target_col],
    key=lambda c: df[c].astype(str).str.len().mean(),
)
print(f"Colonnes détectées -> texte : '{text_col}' | cible : '{target_col}'")

pipeline = Pipeline([
    ("features", FeatureUnion([
        ("word_tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2))),
        ("char_tfidf", TfidfVectorizer(analyzer="char_wb", max_features=10000, ngram_range=(3, 5))),
    ])),
    ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), cv=3)),
])

pipeline.fit(df[text_col].astype(str), df[target_col].astype(str))

joblib.dump(pipeline, OUT_PATH)
print(f"Sauvegardé : {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} Mo)")