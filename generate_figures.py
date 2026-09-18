import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier

from src.structured_pipeline import load_and_prepare
from src.text_pipeline import load_and_prepare as load_text

def make_comparison_chart(results, title, filename):
    fig, ax = plt.subplots(figsize=(7, 5), facecolor='white')
    model_names = list(results.keys())
    acc = [results[m]['accuracy'] for m in model_names]
    f1 = [results[m]['f1_macro'] for m in model_names]
    x = np.arange(len(model_names))
    width = 0.35

    bars1 = ax.bar(x - width/2, acc, width, label='Accuracy', color='#1e3a8a')
    bars2 = ax.bar(x + width/2, f1, width, label='Macro F1-Score', color='#ea580c')

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, f'{h:.3f}',
                     ha='center', fontsize=9, fontweight='bold', color='#1f2937')

    ax.set_ylabel('Score', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=10)
    ax.set_ylim(0, max(max(acc), max(f1)) + 0.12)
    ax.legend(frameon=True, fontsize=9)
    ax.grid(axis='y', alpha=0.25, color='#9ca3af')
    ax.set_facecolor('#fafafa')
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved {filename}")

# ============================================================
# FIGURE 2a: Structured Pipeline
# ============================================================
X, y_tiered = load_and_prepare()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Logistic\nRegression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    'SVM': SVC(C=1, gamma='scale', kernel='rbf', probability=True, class_weight='balanced', random_state=42),
    'Random\nForest': RandomForestClassifier(class_weight='balanced', random_state=42),
}
estimators = [
    ('lr', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)),
    ('svm', SVC(probability=True, class_weight='balanced', random_state=42)),
    ('rf', RandomForestClassifier(class_weight='balanced', random_state=42))
]
models['Stacked\nEnsemble'] = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(max_iter=1000))

struct_results = {}
for name, model in models.items():
    pipe = Pipeline([('scaler', StandardScaler()), ('clf', model)])
    cv = cross_validate(pipe, X, y_tiered, cv=skf, scoring=['accuracy', 'f1_macro'], n_jobs=-1)
    struct_results[name] = {'accuracy': cv['test_accuracy'].mean(), 'f1_macro': cv['test_f1_macro'].mean()}
    print(f"[Structured] {name.replace(chr(10),' ')}: accuracy={struct_results[name]['accuracy']:.3f}, f1_macro={struct_results[name]['f1_macro']:.3f}")

make_comparison_chart(struct_results, 'Structured Pipeline: Accuracy vs. Macro F1-Score', 'figures/fig2a_structured_comparison.png')

# ============================================================
# FIGURE 2b: Text Pipeline
# ============================================================
X_text, y_text, tfidf, df_text = load_text()
skf_text = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

text_models = {
    'Logistic\nRegression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    'SVM': SVC(probability=True, class_weight='balanced', random_state=42),
    'Random\nForest': RandomForestClassifier(class_weight='balanced', random_state=42),
}
estimators_text = [
    ('lr', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)),
    ('svm', SVC(probability=True, class_weight='balanced', random_state=42)),
    ('rf', RandomForestClassifier(class_weight='balanced', random_state=42))
]
text_models['Stacked\nEnsemble'] = StackingClassifier(estimators=estimators_text, final_estimator=LogisticRegression(max_iter=1000))

text_results = {}
for name, model in text_models.items():
    cv = cross_validate(model, X_text, y_text, cv=skf_text, scoring=['accuracy', 'f1_macro'], n_jobs=-1)
    text_results[name] = {'accuracy': cv['test_accuracy'].mean(), 'f1_macro': cv['test_f1_macro'].mean()}
    print(f"[Text] {name.replace(chr(10),' ')}: accuracy={text_results[name]['accuracy']:.3f}, f1_macro={text_results[name]['f1_macro']:.3f}")

make_comparison_chart(text_results, 'Text Pipeline: Accuracy vs. Macro F1-Score', 'figures/fig2b_text_comparison.png')

print("\nDone — both figures saved to figures/")

# ============================================================
# FIGURE: Accuracy vs. High-Risk Recall (the key "misleading accuracy" chart)
# ============================================================
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import classification_report

perclass_results = {}
for name, model in models.items():
    pipe = Pipeline([('scaler', StandardScaler()), ('clf', model)])
    y_pred = cross_val_predict(pipe, X, y_tiered, cv=skf)
    report = classification_report(y_tiered, y_pred, output_dict=True, zero_division=0)
    perclass_results[name] = {
        'accuracy': struct_results[name]['accuracy'],
        'high_risk_recall': report['2']['recall']  # class 2 = High risk
    }
    print(f"[Per-class] {name.replace(chr(10),' ')}: accuracy={perclass_results[name]['accuracy']:.3f}, high_risk_recall={perclass_results[name]['high_risk_recall']:.3f}")

fig, ax = plt.subplots(figsize=(7, 5), facecolor='white')

model_names = list(perclass_results.keys())
acc = [perclass_results[m]['accuracy'] for m in model_names]
recall = [perclass_results[m]['high_risk_recall'] for m in model_names]
x = np.arange(len(model_names))
width = 0.35

bars1 = ax.bar(x - width/2, acc, width, label='Overall Accuracy', color='#1e3a8a')
bars2 = ax.bar(x + width/2, recall, width, label='High-Risk Recall', color='#dc2626')

for bars in [bars1, bars2]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, f'{h:.2f}',
                 ha='center', fontsize=9, fontweight='bold', color='#1f2937')

ax.set_ylabel('Score', fontsize=11)
ax.set_title('Overall Accuracy vs. High-Risk Recall\n(Structured Pipeline)', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, fontsize=10)
ax.set_ylim(0, max(max(acc), max(recall)) + 0.15)
ax.legend(frameon=True, fontsize=9)
ax.grid(axis='y', alpha=0.25, color='#9ca3af')
ax.set_facecolor('#fafafa')
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
plt.savefig('figures/fig3_accuracy_vs_recall.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print("Saved figures/fig3_accuracy_vs_recall.png")

# ============================================================
# FIGURE 4 & 5: Confusion Matrices
# ============================================================
from sklearn.metrics import confusion_matrix
import seaborn as sns

def plot_confusion(y_true, y_pred, labels, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5), facecolor='white')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels,
                cbar=True, ax=ax, annot_kws={'fontsize': 12, 'fontweight': 'bold'})
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('True Label', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved {filename}")

# --- Structured pipeline: SVM, 3-tier ---
svm_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', SVC(C=1, gamma='scale', kernel='rbf', probability=True, class_weight='balanced', random_state=42))
])
y_pred_struct = cross_val_predict(svm_pipe, X, y_tiered, cv=skf)
plot_confusion(y_tiered, y_pred_struct, ['Low', 'Moderate', 'High'],
               'Confusion Matrix: Structured Pipeline (SVM)',
               'figures/fig4_confusion_structured.png')

# --- Text pipeline: Stacked Ensemble, binary ---
stacked_text = text_models['Stacked\nEnsemble']
y_pred_text = cross_val_predict(stacked_text, X_text, y_text, cv=skf_text)
plot_confusion(y_text, y_pred_text, ['Not Depressed', 'Depressed'],
               'Confusion Matrix: Text Pipeline (Stacked Ensemble)',
               'figures/fig5_confusion_text.png')

# ============================================================
# FIGURE 6: LIME Aggregate Word Importance
# ============================================================
import random
from collections import defaultdict
from sklearn.pipeline import make_pipeline
from lime.lime_text import LimeTextExplainer

final_text_pipe = make_pipeline(tfidf, text_models['Stacked\nEnsemble'])
final_text_pipe.fit(df_text['Sentence_clean'], y_text)

explainer = LimeTextExplainer(class_names=['Not Depressed', 'Depressed'])

y_pred_all = final_text_pipe.predict(df_text['Sentence_clean'])
proba_all = final_text_pipe.predict_proba(df_text['Sentence_clean'])[:, 1]
candidates = df_text[(y_text == 1) & (y_pred_all == 1) & (proba_all > 0.85)].index.tolist()

random.seed(42)
sample_idxs = random.sample(candidates, min(80, len(candidates)))

word_weights = defaultdict(list)
for i, idx in enumerate(sample_idxs):
    text = df_text['Sentence_clean'].iloc[idx]
    exp = explainer.explain_instance(text, final_text_pipe.predict_proba, num_features=8)
    for word, weight in exp.as_list():
        word_weights[word].append(weight)
    if i % 20 == 0:
        print(f"LIME progress: {i}/{len(sample_idxs)}")

avg_weights = {w: np.mean(vals) for w, vals in word_weights.items() if len(vals) >= 3}
sorted_words = sorted(avg_weights.items(), key=lambda x: x[1])

top_neg = sorted_words[:10]
top_pos = sorted_words[-10:]

words = [w for w, v in top_neg] + [w for w, v in top_pos]
values = [v for w, v in top_neg] + [v for w, v in top_pos]
colors = ['#1e3a8a' if v < 0 else '#dc2626' for v in values]

fig, ax = plt.subplots(figsize=(8, 7), facecolor='white')
y_pos = range(len(words))
ax.barh(y_pos, values, color=colors)
ax.set_yticks(y_pos)
ax.set_yticklabels(words)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Average LIME Contribution Weight')
ax.set_title('Positive vs Negative Contributions (LIME)\nAggregated over 80 samples', fontweight='bold')

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#dc2626', label='Depressed'),
                    Patch(facecolor='#1e3a8a', label='Not Depressed')]
ax.legend(handles=legend_elements, loc='lower right')
ax.set_facecolor('#fafafa')
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
plt.savefig('figures/fig6_lime_aggregate.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print("Saved figures/fig6_lime_aggregate.png")

print("\nTop words toward Depressed:")
for w, v in top_pos[::-1]:
    print(f"  {w}: {v:.3f}")
print("\nTop words toward Not Depressed:")
for w, v in top_neg:
    print(f"  {w}: {v:.3f}")
    
# ============================================================
# FIGURE 8: ROC/AUC Curves
# ============================================================
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

# --- Structured pipeline: macro-averaged one-vs-rest ROC (3-class) ---
X_train, X_test, y_train, y_test = train_test_split(X, y_tiered, test_size=0.3, stratify=y_tiered, random_state=42)
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])

fig, ax = plt.subplots(figsize=(7, 6), facecolor='white')
colors = {'Logistic\nRegression': '#1e3a8a', 'SVM': '#ea580c', 'Random\nForest': '#16a34a', 'Stacked\nEnsemble': '#9333ea'}

for name, model in models.items():
    pipe = Pipeline([('scaler', StandardScaler()), ('clf', model)])
    pipe.fit(X_train, y_train)
    y_score = pipe.predict_proba(X_test)

    # Macro-average across 3 classes
    fpr_all, tpr_all = [], []
    for i in range(3):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        fpr_all.append(fpr)
        tpr_all.append(tpr)
    all_fpr = np.unique(np.concatenate(fpr_all))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(3):
        mean_tpr += np.interp(all_fpr, fpr_all[i], tpr_all[i])
    mean_tpr /= 3
    macro_auc = auc(all_fpr, mean_tpr)

    label = name.replace(chr(10), ' ')
    ax.plot(all_fpr, mean_tpr, label=f'{label} (AUC = {macro_auc:.2f})', color=colors[name], linewidth=2)
    print(f"[ROC-structured] {label}: macro AUC = {macro_auc:.3f}")

ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random Guess')
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('ROC Curves: Structured Pipeline\n(Macro-Averaged, One-vs-Rest)', fontweight='bold')
ax.legend(fontsize=9, loc='lower right')
ax.set_facecolor('#fafafa')
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig('figures/fig8a_roc_structured.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print("Saved figures/fig8a_roc_structured.png")

# --- Text pipeline: standard binary ROC ---
Xt_train, Xt_test, yt_train, yt_test = train_test_split(X_text, y_text, test_size=0.3, stratify=y_text, random_state=42)

fig, ax = plt.subplots(figsize=(7, 6), facecolor='white')
for name, model in text_models.items():
    model.fit(Xt_train, yt_train)
    y_score = model.predict_proba(Xt_test)[:, 1]
    fpr, tpr, _ = roc_curve(yt_test, y_score)
    roc_auc = auc(fpr, tpr)

    label = name.replace(chr(10), ' ')
    ax.plot(fpr, tpr, label=f'{label} (AUC = {roc_auc:.2f})', color=colors[name], linewidth=2)
    print(f"[ROC-text] {label}: AUC = {roc_auc:.3f}")

ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random Guess')
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('ROC Curves: Text Pipeline (Binary)', fontweight='bold')
ax.legend(fontsize=9, loc='lower right')
ax.set_facecolor('#fafafa')
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig('figures/fig8b_roc_text.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print("Saved figures/fig8b_roc_text.png")

# ============================================================
# FIGURE 7: Violin Plot — Accuracy Distribution Across Pipelines
# ============================================================
import pandas as pd

# Collect per-fold accuracy scores (not just the mean) for both pipelines
struct_fold_scores = []
for name, model in models.items():
    pipe = Pipeline([('scaler', StandardScaler()), ('clf', model)])
    cv = cross_validate(pipe, X, y_tiered, cv=skf, scoring=['accuracy'], n_jobs=-1)
    struct_fold_scores.extend(cv['test_accuracy'])

text_fold_scores = []
for name, model in text_models.items():
    cv = cross_validate(model, X_text, y_text, cv=skf_text, scoring=['accuracy'], n_jobs=-1)
    text_fold_scores.extend(cv['test_accuracy'])

violin_df = pd.DataFrame({
    'Accuracy': struct_fold_scores + text_fold_scores,
    'Pipeline': ['Structured Data'] * len(struct_fold_scores) + ['Text Data'] * len(text_fold_scores)
})

fig, ax = plt.subplots(figsize=(7, 5), facecolor='white')
sns.violinplot(data=violin_df, x='Pipeline', y='Accuracy', ax=ax,
                palette={'Structured Data': '#1e3a8a', 'Text Data': '#ea580c'})
ax.set_title('Accuracy Distribution Across Pipelines\n(All Models, All Folds)', fontweight='bold')
ax.set_ylabel('Accuracy', fontsize=11)
ax.set_xlabel('')
ax.grid(axis='y', alpha=0.25, color='#9ca3af')
ax.set_facecolor('#fafafa')
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
plt.savefig('figures/fig7_violin_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print("Saved figures/fig7_violin_comparison.png")

print(f"\nStructured accuracy: mean={np.mean(struct_fold_scores):.3f}, std={np.std(struct_fold_scores):.3f}")
print(f"Text accuracy: mean={np.mean(text_fold_scores):.3f}, std={np.std(text_fold_scores):.3f}")