import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))  # so we can import from src/

import re
import joblib
import pandas as pd
from typing import List, Optional
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from lime.lime_text import LimeTextExplainer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(
    CORSMiddleware, 
    allow_origins=["*"], 
    allow_methods=["*"], 
    allow_headers=["*"]
)

MODELS_DIR = Path(__file__).parent.parent / "models"
text_model = joblib.load(MODELS_DIR / "text_model.pkl")
structured_model = joblib.load(MODELS_DIR / "structured_model.pkl")
saved_names = joblib.load(MODELS_DIR / "structured_feature_names.pkl")

# Determine correct index for 'Depressed' vs 'Not Depressed'
def get_depressed_index():
    if hasattr(text_model, "classes_"):
        classes = list(text_model.classes_)
        for idx, c in enumerate(classes):
            if str(c).strip().lower() in ['depressed', '1', 'depression', 'positive']:
                return idx
        if 1 in classes:
            return classes.index(1)
    return 1

DEPRESSED_IDX = get_depressed_index()
NOT_DEPRESSED_IDX = 0 if DEPRESSED_IDX == 1 else 1

class_labels = ['Not Depressed', 'Depressed'] if DEPRESSED_IDX == 1 else ['Depressed', 'Not Depressed']
explainer = LimeTextExplainer(class_names=class_labels)

stop_words = set(stopwords.words('english'))
NEGATION_WORDS = {"not", "no", "nor", "never", "cannot", "cant", "wasnt", "isnt", "arent", "dont", "didnt", "wont"}

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = text.replace('’', "'").replace('‘', "'")  # normalize smart quotes
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [w for w in tokens if (w not in stop_words or w in NEGATION_WORDS) and len(w) > 1]
    # Fallback to plain lowered words if aggressive filtering strips too much
    if not tokens:
        tokens = [w for w in text.split() if len(w) > 1]
    return ' '.join(tokens)

CRISIS_PATTERNS = [
    r"suicid", r"kill\s*(myself|me)", r"end(ing)?\s*(my\s*life|it\s*all)",
    r"want(ed)?\s*to\s*die", r"don'?t\s*want\s*to\s*live", r"no\s*reason\s*to\s*live",
    r"better\s*off\s*dead", r"self[\s-]?harm", r"hurt(ing)?\s*myself",
    r"cutting\s*myself", r"can'?t\s*go\s*on", r"give\s*up\s*on\s*life",
]

def check_crisis(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(p, lowered) for p in CRISIS_PATTERNS)

class TextInput(BaseModel):
    sentence: str

@app.post("/api/predict/text")
def predict_text(input: TextInput):
    sentence = input.sentence
    if not sentence or not sentence.strip():
        return {"error": "empty input", "words": []}

    if check_crisis(sentence):
        return {"crisis": True, "label": "Crisis", "confidence": 1.0, "words": []}

    cleaned = clean_text(sentence)
    # Ensure text is not overly reduced
    eval_text = cleaned if len(cleaned.split()) >= 3 else sentence.lower()

    proba = text_model.predict_proba([eval_text])[0]

    depressed_prob = float(proba[DEPRESSED_IDX])
    not_depressed_prob = float(proba[NOT_DEPRESSED_IDX])

    is_depressed = depressed_prob >= 0.5
    label = "Depressed" if is_depressed else "Not Depressed"
    confidence = depressed_prob if is_depressed else not_depressed_prob

    words = []
    try:
        num_feats = min(8, max(len(eval_text.split()), 1))
        exp = explainer.explain_instance(
            eval_text,
            text_model.predict_proba,
            num_features=num_feats,
            labels=[DEPRESSED_IDX]
        )
        # Weight > 0 pushes toward Depressed, Weight < 0 pushes toward Not Depressed
        words = [{"word": w, "weight": float(wt)} for w, wt in exp.as_list(label=DEPRESSED_IDX)]
    except Exception as e:
        print(f"LIME error: {e}")
        words = [{"word": w, "weight": 0.1 if is_depressed else -0.1} for w in eval_text.split()[:6]]

    return {
        "crisis": False,
        "label": label,
        "confidence": confidence,
        "words": words
    }

all_conditions = [
    "Allergy problems", "Anorexia", "Anxiety Disorder", "Asthma", "Bulimia",
    "Chronic Fatigue Syndrome", "Depression", "Diabetes", "Endometriosis",
    "Genital Herpes", "Genital warts/HPV", "Hepatitis B or C", "High blood pressure",
    "High cholesterol", "HIV infection", "Repetitive stress injury", "Seasonal Affect Disorder",
    "Substance abuse problem", "Back pain", "Broken bone/fracture", "Bronchitis",
    "Chlamydia", "Ear Infection", "Gonorrhea", "Mononucleosis",
    "Pelvic Inflammatory Disease", "Sinus Infection", "Strep throat", "Tuberculosis"
]
all_races = ["White", "Black", "Hispanic/Latino", "Asian/Pacific Islander", "American Indian/Alaskan Native", "Other"]

class StructuredInput(BaseModel):
    year: int
    general_health: str
    gad7: List[int]          # 7 values, 0-3 each
    acha_times: List[str]    # 7 values, from freq_order keys
    acha_depression: str
    acha_services: List[str] # 3 values: N/A/No/Yes
    sex: str
    fulltime: str
    international: str
    races: List[str] = []
    conditions: List[str] = []

@app.post("/api/predict/structured")
def predict_structured(input: StructuredInput):
    health_order = {'Poor': 0, 'Fair': 1, 'Good': 2, 'Very Good': 3, 'Excellent': 4}
    freq_order = {'Never': 0, '1-2 times': 1, '3-4 times': 2, '5-6 times': 3,
                  '7-8 times': 4, '9-10 times': 5, '11 or more times': 6}
    services_map = {'N/A': 0, 'No': 1, 'Yes': 2}

    gad7_comp = sum(input.gad7)
    condition_flags = [1 if c in input.conditions else 0 for c in all_conditions]
    conditions_comp = sum(condition_flags)
    race_flags = [1 if r in input.races else 0 for r in all_races]

    row = {
        'year_1': input.year,
        'general_health': health_order.get(input.general_health, 2),
        **{f'gad7_{i+1}NUM': v for i, v in enumerate(input.gad7)},
        'gad7_COMP': gad7_comp,
        **{f'acha_12months_times_{i+1}': freq_order.get(v, 0) for i, v in enumerate(input.acha_times)},
        'acha_depression': 1 if input.acha_depression == 'Yes' else 0,
        'acha_12months_any_comp': conditions_comp,
        'sex': 1 if input.sex == 'Female' else 0,
        'fulltime': 1 if input.fulltime == 'Yes' else 0,
        'international': 1 if input.international == 'Yes' else 0,
        'acha_services_1_enc': services_map.get(input.acha_services[0], 0),
        'acha_services_2_enc': services_map.get(input.acha_services[1], 0),
        'acha_services_3_enc': services_map.get(input.acha_services[2], 0),
    }
    for i, flag in enumerate(condition_flags, start=1):
        row[f'acha_12months_any_{i}NUM'] = flag
    for i, flag in enumerate(race_flags, start=1):
        row[f'race_{i}'] = flag

    X_input = pd.DataFrame([row])[saved_names]
    proba = structured_model.predict_proba(X_input)[0]
    tier_names = ['Low', 'Moderate', 'High']
    predicted_tier = tier_names[int(proba.argmax())]

    return {"tier": predicted_tier, "confidence": float(proba.max())}