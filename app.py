import gradio as gr
import joblib
import re
import pandas as pd
import nltk
from pathlib import Path

nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from lime.lime_text import LimeTextExplainer

# ============================================================
# LOAD MODELS
# ============================================================
MODELS_DIR = Path(__file__).parent / "models"

text_model = joblib.load(MODELS_DIR / "text_model.pkl")
structured_model = joblib.load(MODELS_DIR / "structured_model.pkl")
saved_names = joblib.load(MODELS_DIR / "structured_feature_names.pkl")

explainer = LimeTextExplainer(class_names=['Not Depressed', 'Depressed'])
stop_words = set(stopwords.words('english'))

# ============================================================
# TEXT PIPELINE
# ============================================================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words and len(w) > 1]
    return ' '.join(tokens)

# ============================================================
# STRUCTURED PIPELINE
# ============================================================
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

def predict_structured(
    year, general_health,
    gad7_1, gad7_2, gad7_3, gad7_4, gad7_5, gad7_6, gad7_7,
    acha_times_1, acha_times_2, acha_times_3, acha_times_4, acha_times_5, acha_times_6, acha_times_7,
    acha_depression, acha_services_1, acha_services_2, acha_services_3,
    sex, fulltime, international,
    race_selections, conditions_selected
):
    health_order = {'Poor': 0, 'Fair': 1, 'Good': 2, 'Very Good': 3, 'Excellent': 4}
    freq_order = {'Never': 0, '1-2 times': 1, '3-4 times': 2, '5-6 times': 3,
                  '7-8 times': 4, '9-10 times': 5, '11 or more times': 6}
    services_map = {'N/A': 0, 'No': 1, 'Yes': 2}

    gad7_vals = [gad7_1, gad7_2, gad7_3, gad7_4, gad7_5, gad7_6, gad7_7]
    gad7_comp = sum(gad7_vals)

    condition_flags = [1 if c in conditions_selected else 0 for c in all_conditions]
    conditions_comp = sum(condition_flags)
    race_flags = [1 if r in race_selections else 0 for r in all_races]

    row = {
        'year_1': year,
        'general_health': health_order[general_health],
        'gad7_1NUM': gad7_1, 'gad7_2NUM': gad7_2, 'gad7_3NUM': gad7_3, 'gad7_4NUM': gad7_4,
        'gad7_5NUM': gad7_5, 'gad7_6NUM': gad7_6, 'gad7_7NUM': gad7_7,
        'gad7_COMP': gad7_comp,
        'acha_12months_times_1': freq_order[acha_times_1], 'acha_12months_times_2': freq_order[acha_times_2],
        'acha_12months_times_3': freq_order[acha_times_3], 'acha_12months_times_4': freq_order[acha_times_4],
        'acha_12months_times_5': freq_order[acha_times_5], 'acha_12months_times_6': freq_order[acha_times_6],
        'acha_12months_times_7': freq_order[acha_times_7],
        'acha_depression': 1 if acha_depression == 'Yes' else 0,
        'acha_12months_any_comp': conditions_comp,
        'sex': 1 if sex == 'Female' else 0,
        'fulltime': 1 if fulltime == 'Yes' else 0,
        'international': 1 if international == 'Yes' else 0,
        'acha_services_1_enc': services_map[acha_services_1],
        'acha_services_2_enc': services_map[acha_services_2],
        'acha_services_3_enc': services_map[acha_services_3],
    }
    for i, flag in enumerate(condition_flags, start=1):
        row[f'acha_12months_any_{i}NUM'] = flag
    for i, flag in enumerate(race_flags, start=1):
        row[f'race_{i}'] = flag

    X_input = pd.DataFrame([row])[saved_names]
    proba = structured_model.predict_proba(X_input)[0]
    tier_names = ['Low', 'Moderate', 'High']
    predicted_tier = tier_names[proba.argmax()]
    return predicted_tier, proba.max()

# ============================================================
# STYLING
# ============================================================
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
* { font-family: 'Inter', sans-serif !important; }

.gradio-container {
    position: relative !important;
    max-width: 900px !important;
    margin: auto !important;
    background:
        radial-gradient(circle at 15% 20%, rgba(129,140,248,0.45) 0%, transparent 45%),
        radial-gradient(circle at 85% 25%, rgba(196,181,253,0.45) 0%, transparent 45%),
        radial-gradient(circle at 50% 85%, rgba(165,180,252,0.4) 0%, transparent 45%),
        linear-gradient(-45deg, #eef1fb, #e6e9fa, #f0ecfa, #e9effa);
    background-size: 180% 180%, 180% 180%, 180% 180%, 400% 400%;
    animation: bgDrift 22s ease-in-out infinite;
}
@keyframes bgDrift {
    0%   { background-position: 15% 20%, 85% 25%, 50% 85%, 0% 50%; }
    50%  { background-position: 30% 40%, 65% 45%, 60% 65%, 100% 50%; }
    100% { background-position: 15% 20%, 85% 25%, 50% 85%, 0% 50%; }
}

#header-box, .gr-accordion, .result-card, button.primary { position: relative; z-index: 1; }

#header-box {
    background: linear-gradient(120deg, #4f46e5, #7c3aed);
    padding: 36px 28px; border-radius: 16px; color: white; text-align: center;
    box-shadow: 0 10px 30px rgba(79,70,229,0.35); margin-bottom: 20px;
}
#header-box h1 { margin: 0; font-size: 30px; font-weight: 700; letter-spacing: -0.5px; }
#header-box p { margin: 10px 0 0 0; opacity: 0.92; font-size: 14px; max-width: 480px; margin-left: auto; margin-right: auto; }

.gr-accordion {
    background: rgba(255,255,255,0.9) !important; backdrop-filter: blur(8px);
    border-radius: 12px !important; box-shadow: 0 4px 16px rgba(79,70,229,0.1) !important;
    border: 1px solid rgba(129,140,248,0.15) !important; margin-bottom: 12px !important;
}

button.primary {
    background: linear-gradient(120deg, #4f46e5, #7c3aed) !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    box-shadow: 0 6px 18px rgba(79,70,229,0.4) !important;
}

.result-card {
    padding: 26px; border-radius: 14px; box-shadow: 0 8px 24px rgba(79,70,229,0.12);
    margin-top: 14px; background: rgba(255,255,255,0.92); backdrop-filter: blur(8px);
    border: 1px solid rgba(255,255,255,0.5);
}

.progress-track {
    width: 100%; height: 14px; border-radius: 7px;
    background: linear-gradient(90deg, #0d9488 0%, #d97706 50%, #e11d48 100%);
    position: relative; margin: 16px 0;
}
.progress-marker {
    position: absolute; top: -5px; width: 4px; height: 24px;
    background: #312e81; border-radius: 2px;
}
"""

ADVICE = {
    "Low": ("#0d9488", "Low Risk", "No strong signs of elevated risk detected. Keep up healthy routines — sleep, exercise, and staying connected with friends."),
    "Moderate": ("#d97706", "Moderate Risk", "Some signs worth paying attention to. Consider talking to a campus counselor or a trusted person — early conversations help."),
    "High": ("#e11d48", "High Risk", "Several strong signals present. Please consider reaching out to a mental health professional soon. If you're in crisis, contact a crisis helpline or campus emergency services immediately."),
}
TIER_POSITION = {"Low": 15, "Moderate": 50, "High": 85}

def badge_html(color, label, message, tier_position=None):
    marker = f"<div class='progress-track'><div class='progress-marker' style='left:{tier_position}%;'></div></div>" if tier_position is not None else ""
    return f"""
    <div class='result-card' style='background:{color}15; border-left: 6px solid {color};'>
        <h2 style='color:{color};margin:0 0 6px 0;font-size:22px;'>{label}</h2>
        {marker}
        <p style='margin:8px 0 0 0;color:#333;font-size:15px;line-height:1.5;'>{message}</p>
    </div>
    """

import re

CRISIS_PATTERNS = [
    r"suicid",                          # suicide, suicidal, suicides — covers your original "suicide" entry, broadened
    r"kill\s*(myself|me)",              # kill myself, kill me
    r"end(ing)?\s*(my\s*life|it\s*all)", # end my life, ending it, end it all
    r"want(ed)?\s*to\s*die",            # want to die, wanted to die
    r"don'?t\s*want\s*to\s*live",
    r"no\s*reason\s*to\s*live",
    r"better\s*off\s*dead",
    r"self[\s-]?harm",                  # self harm, self-harm
    r"hurt(ing)?\s*myself",
    r"cutting\s*myself",
    r"can'?t\s*go\s*on",
    r"give\s*up\s*on\s*life",
]

def check_crisis(text):
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in CRISIS_PATTERNS)

CRISIS_MESSAGE = """
<div class='result-card' style='background:#fef2f2; border-left: 6px solid #dc2626;'>
    <h2 style='color:#dc2626;margin:0 0 10px 0;font-size:22px;'>⚠️ We're concerned about you</h2>
    <p style='margin:0 0 12px 0;color:#333;font-size:15px;line-height:1.6;'>
        What you've shared sounds really serious. Please reach out for support right now:
    </p>
    <p style='margin:0;color:#333;font-size:15px;line-height:1.8;'>
        <b>🇮🇳 India:</b> AASRA — 91-9820466726 (24/7)<br>
        <b>🇺🇸 US:</b> 988 Suicide & Crisis Lifeline — call or text 988<br>
        <b>International:</b> findahelpline.com
    </p>
</div>
"""

def run_text_analysis(sentence):
    if not sentence.strip():
        return "<p>Please enter a sentence.</p>", ""

    if check_crisis(sentence):
        return CRISIS_MESSAGE, ""

    cleaned = clean_text(sentence)
    proba = text_model.predict_proba([cleaned])[0]
    confidence = max(proba)
    is_depressed = proba[1] > 0.5
    label = "Depressed" if is_depressed else "Not Depressed"
    color = "#e11d48" if is_depressed else "#0d9488"
    flag = " — borderline, low confidence" if confidence < 0.75 else ""
    badge = badge_html(color, label, f"Confidence: {confidence:.0%}{flag}")

    exp = explainer.explain_instance(cleaned, text_model.predict_proba, num_features=8)
    words = dict(exp.as_list())
    html_words = []
    for w, weight in sorted(words.items(), key=lambda x: -abs(x[1])):
        c = "#fecdd3" if weight > 0 else "#99f6e4"
        html_words.append(f"<span style='background:{c};padding:4px 10px;border-radius:16px;margin:3px;display:inline-block;font-size:13px;font-weight:600;'>{w}</span>")
    lime_html = "<div class='result-card' style='background:rgba(255,255,255,0.9);'><b>Influential words:</b><br><br>" + " ".join(html_words) + "</div>"
    return badge, lime_html

def run_structured_assessment(year, general_health, g1,g2,g3,g4,g5,g6,g7,
                               t1,t2,t3,t4,t5,t6,t7,
                               acha_dep, s1, s2, s3, sex, fulltime, intl,
                               races, conditions):
    tier, confidence = predict_structured(
        year, general_health, g1,g2,g3,g4,g5,g6,g7,
        t1,t2,t3,t4,t5,t6,t7, acha_dep, s1, s2, s3,
        sex, fulltime, intl, races, conditions
    )
    color, label, msg = ADVICE[tier]
    return badge_html(color, label, f"{msg}<br><br><b>Confidence:</b> {confidence:.0%}", TIER_POSITION[tier])

# ============================================================
# UI
# ============================================================
freq_choices = ['Never', '1-2 times', '3-4 times', '5-6 times', '7-8 times', '9-10 times', '11 or more times']
gad7_labels = [
    "Feeling nervous, anxious, or on edge", "Not being able to stop or control worrying",
    "Worrying too much about different things", "Trouble relaxing",
    "Being so restless that it's hard to sit still", "Becoming easily annoyed or irritable",
    "Feeling afraid as if something awful might happen"
]
times_labels = [
    "Felt things were hopeless", "Felt overwhelmed by all you had to do",
    "Felt exhausted (not from physical activity)", "Felt very sad",
    "Felt so depressed it was difficult to function", "Seriously considered attempting suicide",
    "Attempted suicide"
]

with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo"), css=custom_css) as demo:
    gr.HTML("""
    <div id='header-box'>
        <h1>🧠 Student Mental Wellbeing Screener</h1>
        <p>A dual-pipeline ML tool estimating depression risk from text and survey signals — for guidance, not diagnosis.</p>
    </div>
    """)

    with gr.Tab("📝 Text Analysis"):
        text_input = gr.Textbox(label="How are you feeling?", placeholder="Describe your day, thoughts, or mood...", lines=3)
        text_btn = gr.Button("Analyze", variant="primary")
        text_output = gr.HTML()
        lime_output = gr.HTML()
        text_btn.click(run_text_analysis, inputs=text_input, outputs=[text_output, lime_output])

    with gr.Tab("📋 Risk Assessment"):
        with gr.Accordion("👤 General Wellbeing", open=True):
            year = gr.Number(label="Birth Year", value=2003)
            general_health = gr.Radio(['Poor','Fair','Good','Very Good','Excellent'], label="How would you describe your general health?", value='Good')

        with gr.Accordion("😰 Anxiety — last 2 weeks", open=False):
            gad7_inputs = [gr.Radio([0,1,2,3], label=l, value=0) for l in gad7_labels]

        with gr.Accordion("📅 Last 12 months, how often have you...", open=False):
            times_inputs = [gr.Dropdown(freq_choices, label=l, value='Never') for l in times_labels]

        with gr.Accordion("🩺 Diagnosis & Services", open=False):
            acha_dep = gr.Radio(['No','Yes'], label="Ever diagnosed with depression?", value='No')
            s1 = gr.Radio(['N/A','No','Yes'], label="Diagnosed within the last 12 months?", value='N/A')
            s2 = gr.Radio(['N/A','No','Yes'], label="Currently in therapy?", value='N/A')
            s3 = gr.Radio(['N/A','No','Yes'], label="Currently on medication?", value='N/A')

        with gr.Accordion("🧬 Demographics", open=False):
            sex = gr.Radio(['Male','Female'], label="Sex", value='Female')
            fulltime = gr.Radio(['No','Yes'], label="Full-time student?", value='Yes')
            intl = gr.Radio(['No','Yes'], label="International student?", value='No')
            races = gr.CheckboxGroup(all_races, label="Race (select all that apply)")

        with gr.Accordion("❤️ Health History — last 12 months", open=False):
            conditions = gr.CheckboxGroup(all_conditions, label="Select all that apply")

        struct_btn = gr.Button("Get Risk Assessment", variant="primary")
        struct_output = gr.HTML()

        struct_btn.click(
            run_structured_assessment,
            inputs=[year, general_health] + gad7_inputs + times_inputs + [acha_dep, s1, s2, s3, sex, fulltime, intl, races, conditions],
            outputs=struct_output
        )

    demo.load(None, None, None, js="""
        () => {
            document.body.classList.remove('dark');
            document.documentElement.classList.remove('dark');
        }
    """)

if __name__ == "__main__":
    demo.launch()