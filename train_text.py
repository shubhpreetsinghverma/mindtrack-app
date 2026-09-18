import joblib
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier

from src.text_pipeline import load_and_prepare

X_text, y_text, tfidf, df = load_and_prepare()

skf_text = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

text_models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    'SVM': SVC(probability=True, class_weight='balanced', random_state=42),
    'Random Forest': RandomForestClassifier(class_weight='balanced', random_state=42),
}
estimators = [
    ('lr', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)),
    ('svm', SVC(probability=True, class_weight='balanced', random_state=42)),
    ('rf', RandomForestClassifier(class_weight='balanced', random_state=42))
]
text_models['Stacked Ensemble'] = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(max_iter=1000))

scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']

print("=== Cross-validation results (text pipeline) ===\n")
for name, model in text_models.items():
    cv_results = cross_validate(model, X_text, y_text, cv=skf_text, scoring=scoring, n_jobs=-1)
    print(f"--- {name} ---")
    for metric in scoring:
        mean, std = cv_results[f'test_{metric}'].mean(), cv_results[f'test_{metric}'].std()
        print(f"{metric}: {mean:.3f} ± {std:.3f}")
    print()

# Fit final Stacked Ensemble (our chosen best model) on all data, wrapped with TF-IDF, and save
final_pipe = make_pipeline(tfidf, text_models['Stacked Ensemble'])
final_pipe.fit(df['Sentence_clean'], y_text)

joblib.dump(final_pipe, 'models/text_model.pkl')
print("Saved models/text_model.pkl")