# MindTrack

A depression-risk screening tool for university students. It reads either a short survey or a few sentences in the student's own words, gives a result, and shows which words shaped it.

**[Try the live app](https://mindtrack-app-five.vercel.app/)** (the first result can take about a minute, because the free server goes to sleep)

> **MindTrack is a research project, not a medical service.** It does not diagnose anything. If you are struggling, please talk to someone you trust or find a helpline at [findahelpline.com](https://findahelpline.com).

![Accuracy versus recall](figures/fig3_accuracy_vs_recall.png)

## Why the most accurate model was the wrong one

On the survey data, the stacked ensemble had the best accuracy, 53.7%, but it did not find a single high-risk student. The SVM scored lower, 45.3%, and found 39% of them. A screening tool that misses everyone at risk is no use, so the SVM is the one deployed.

## Two separate pipelines

The datasets come from unrelated groups of people, so the pipelines are never combined.

| | Survey pipeline | Text pipeline |
|---|---|---|
| Input | Anxiety, health and recent experiences | A few sentences |
| Output | Low, moderate or high risk | Depressed or not depressed, with LIME word highlights |
| Deployed model | SVM | TF-IDF with a stacked ensemble |
| Macro F1 | 0.41 | 0.75 |
| Accuracy | 45.3% | 76.8% |

Scores are 5-fold cross-validation averages. All PHQ-9 answers are removed from the survey inputs, because the risk label is calculated from them. Full tables: [`results_structured.txt`](results_structured.txt) and [`results_text.txt`](results_text.txt).

Messages that match crisis phrases skip the model completely.

## Limitations

- The survey model still misses most high-risk students.
- The text was machine-translated from Bengali to English, and some sentences lost their meaning.
- In the text results, TF-IDF was fitted before cross-validation. Fitting it inside each fold gives a macro F1 of 0.746 instead of 0.752.

## Run it

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

The API docs open at `http://localhost:8000/docs`. The pages in `frontend/` call the hosted API, so change the address there to use your local one.

To retrain the models:

```bash
python train_structured.py
python train_text.py
```

## Paper

*Explainable and Deployed Depression Risk Screening from Independent Survey and Text Pipelines Among University Students*, by Shubhpreet Singh Verma, Anvi Jain and Dr. Divya Gautam. Presented at WCCG 2026.

Web app by Shubhpreet Singh Verma and Anvi Jain. There is also a separate [Android wellbeing app](https://github.com/shubhpreetsinghverma/MindTrack-AndroidApp).
