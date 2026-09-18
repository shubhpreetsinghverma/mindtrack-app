import joblib
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier

from src.structured_pipeline import load_and_prepare

X, y_tiered = load_and_prepare()

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    'SVM': SVC(C=1, gamma='scale', kernel='rbf', probability=True, class_weight='balanced', random_state=42),
    'Random Forest': RandomForestClassifier(class_weight='balanced', random_state=42),
}
estimators = [
    ('lr', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)),
    ('svm', SVC(probability=True, class_weight='balanced', random_state=42)),
    ('rf', RandomForestClassifier(class_weight='balanced', random_state=42))
]
models['Stacked Ensemble'] = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(max_iter=1000))

scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']

print("=== Cross-validation results (structured pipeline) ===\n")
for name, model in models.items():
    pipe = Pipeline([('scaler', StandardScaler()), ('clf', model)])
    cv_results = cross_validate(pipe, X, y_tiered, cv=skf, scoring=scoring, n_jobs=-1)
    print(f"--- {name} ---")
    for metric in scoring:
        mean, std = cv_results[f'test_{metric}'].mean(), cv_results[f'test_{metric}'].std()
        print(f"{metric}: {mean:.3f} ± {std:.3f}")
    print()

# Fit final SVM (our chosen best model) on all data and save
final_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', SVC(C=1, gamma='scale', kernel='rbf', probability=True, class_weight='balanced', random_state=42))
])
final_pipe.fit(X, y_tiered)

joblib.dump(final_pipe, 'models/structured_model.pkl')
joblib.dump(list(X.columns), 'models/structured_feature_names.pkl')
print("Saved models/structured_model.pkl and models/structured_feature_names.pkl")