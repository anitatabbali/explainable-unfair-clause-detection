# Explainable detection of unfair clauses in Terms of Service

Coursework project for COMP1818 Artificial Intelligence Applications (University of Greenwich, 2026).

The project replicates the TF-IDF + SVM baseline from the LexGLUE benchmark on the **UNFAIR-ToS** dataset,
compares it with simple baselines and keyword rules, builds a hybrid "rules + SVM" model, and checks how
faithful LIME explanations of the model are.

## Dataset

- **UNFAIR-ToS** from LexGLUE: <https://huggingface.co/datasets/coastalcph/lex_glue> (config `unfair_tos`)
- Sentences from online Terms of Service, each labelled with zero or more of 8 unfair-clause types
  (limitation of liability, unilateral termination, unilateral change, content removal, contract by using,
  choice of law, jurisdiction, arbitration). Sentences with no label are "fair".
- Split: 5,532 train / 2,275 validation / 1,607 test.

## Method

1. **Replication** of the LexGLUE TF-IDF + linear SVM baseline (one-vs-rest `LinearSVC`, C=1).
2. **Trivial baselines**: always "fair" and random (stratified) predictions.
3. **Keyword rules** (symbolic baseline) for 5 clause types, keywords chosen from the training set.
4. **Hybrid models** combining rules and the SVM (A, B and C). In Hybrid C the SVM decides, and a rule can
   add a label only when the SVM score is above a threshold *t* = -0.4 (chosen on the validation set).
5. **Explanations** with LIME, and a faithfulness check (comprehensiveness and sufficiency, as in ERASER)
   against a random-word-deletion control.

All models are scored on the same test set with the same metrics (micro-F1 and macro-F1, using the
LexGLUE scoring that adds a "fair" class).

## Results (test set)

| Model | Micro-F1 | Macro-F1 |
|---|---:|---:|
| Always "fair" | 88.9 | 10.5 |
| Random (stratified) | 79.0 | 11.7 |
| Keyword rules | 79.0 | 31.9 |
| Hybrid A | 80.9 | 51.4 |
| Hybrid B | 81.1 | 54.9 |
| SVM, balanced class weights | 94.0 | 74.8 |
| TF-IDF + SVM (replication) | 94.7 | 75.0 |
| **Hybrid C (chosen model)** | **94.3** | **75.8** |
| Legal-BERT (reported in LexGLUE paper) | 96.0 | 83.0 |

**Explanation faithfulness** (LIME, top-3 words, 111 correctly flagged test sentences):
comprehensiveness 0.268, sufficiency -0.084, random-deletion control -0.004.
Removing the words LIME picks changes the prediction much more than removing random words,
so the explanations are faithful for every clause type.

## Files

| File | What it is |
|---|---|
| `notebook.ipynb` | Main Google Colab notebook with all experiments, run top to bottom. It also saves `faithfulness_results.csv` (per-sentence LIME faithfulness scores). |
| `report/report.pdf` | 4-page report |
| `report/latex/` | LaTeX source of the report (`report.tex`, `references_AI.bib`, template files, threshold figure) |

## How to run

Open the notebook in Google Colab and choose **Runtime > Run all**. It downloads the dataset from
Hugging Face and runs on CPU (no GPU needed).

## References

- Chalkidis et al. (2022). *LexGLUE: A Benchmark Dataset for Legal Language Understanding in English.* ACL. Code: <https://github.com/coastalcph/lex-glue>
- Lippi et al. (2019). *CLAUDETTE: an automated detector of potentially unfair clauses in online terms of service.* Artificial Intelligence and Law.
- Chalkidis et al. (2020). *LEGAL-BERT: The Muppets straight out of Law School.* Findings of EMNLP.
- Ribeiro, Singh and Guestrin (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier.* KDD.
- DeYoung et al. (2020). *ERASER: A Benchmark to Evaluate Rationalized NLP Models.* ACL.
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR.
- Chalkidis (2023). *ChatGPT may Pass the Bar Exam soon, but has a Long Way to Go for the LexGLUE benchmark.* arXiv:2304.12202.
