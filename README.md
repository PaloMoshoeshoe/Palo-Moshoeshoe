# Interpretable vs. black-box models on the Default of Credit Card Clients data

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PaloMoshoeshoe/Palo-Moshoeshoe/blob/main/Chapter3_Methodology_DoCC.ipynb)

This repository contains the analysis code for the methodology (Chapter 3) of a thesis comparing **intrinsically
interpretable** machine-learning models with **black-box** models on a credit-default problem: predicting whether a
credit-card client will default, with the UCI *Default of Credit Card Clients* dataset (Yeh, 2009).

A single notebook, [`Chapter3_Methodology_DoCC.ipynb`](Chapter3_Methodology_DoCC.ipynb), runs the whole pipeline:
data download and checks, fold-wise preprocessing, seven untuned models, repeated cross-validation with every decision
taken at a common review capacity, surrogate fidelity with out-of-fold training labels, and corrected confidence
intervals. It writes ready-to-use tables (CSV), figures (PNG and PDF) and a report that collects every table for
Chapter 4 (`report_for_chapter4.md`).

> **Version 2 (December 2026).** The design was corrected after supervisor feedback: (1) every model now flags its
> riskiest 22% of accounts, so all models are compared at the same review capacity instead of at their own 0.5 rule;
> (2) surrogates are trained on the black box's **out-of-fold** decisions inside each training fold, with in-sample
> decisions kept as a comparison; (3) the two stability settings from the pilot run (EBM `max_delta_step = 1.0`;
> GOSDT threshold guessing without column elimination) are part of the configuration. Results go to
> `results_<mode>_v2/`, so earlier results are left untouched.

## Research questions

**Main question.** To what extent can intrinsically interpretable models match the predictive performance of
black-box models and reproduce their predictions, including their errors, on a structured binary classification
dataset? The question is asked of untuned models: neither side is tuned on the data.

| | Question | Answered by |
|---|---|---|
| **SQ1** | How large is the difference in discrimination, measured by ROC-AUC, between each interpretable model and each black-box model, how precisely can it be estimated, and can it be distinguished from zero? | **Stage 1**: all 7 models are trained on the true target and compared on held-out folds |
| **SQ2** | When trained on each black box's out-of-fold predicted labels, how closely do the interpretable models reproduce its decisions, including its errors, on held-out data? | **Stage 2**: each interpretable model is retrained on each black box's out-of-fold decisions (12 surrogates) and its agreement with that black box is measured on held-out folds |

## Repository contents

| File | Purpose |
|---|---|
| `Chapter3_Methodology_DoCC.ipynb` | The full analysis (Google Colab or Jupyter) |
| `requirements.txt` | Pinned package versions for running the notebook locally with Python 3.12 |
| `README.md` | This file |

## Quick start

### Google Colab (recommended)

1. Click the **Open in Colab** badge above.
2. Choose a Python 3.12 runtime: *Runtime → Change runtime type → Runtime version →* **2026.07**.
3. *Runtime → Run all*. Allow access to Google Drive when asked; results are saved there.
4. The first run uses `RUN_MODE = "smoke"`, a quick check of the whole pipeline. When it finishes, set
   `RUN_MODE = "full"` in the configuration cell and run all cells again to produce the thesis results.

### Local Jupyter

```bash
git clone https://github.com/PaloMoshoeshoe/Palo-Moshoeshoe.git
cd Palo-Moshoeshoe
conda create -n gosdt312 python=3.12      # or any other Python 3.12 virtual environment
conda activate gosdt312
pip install -r requirements.txt jupyterlab
jupyter lab Chapter3_Methodology_DoCC.ipynb
```

If you open the notebook from a Jupyter installation in a different environment, or from VS Code, register this
environment as a kernel and select it there:
`python -m ipykernel install --user --name gosdt312 --display-name "Python 3.12 (GOSDT)"`.

### Why Python 3.12?

GOSDT 1.0.4 ships ready-made installers (wheels) for Python 3.9–3.12 only. Colab's newest runtime uses Python 3.13,
so pick the **2026.07** runtime as above. If you stay on Python 3.13 in Colab, the setup cell compiles GOSDT from
source instead, which takes about 2–3 extra minutes. Locally, with Python 3.13 or later, create a Python 3.12
environment as shown.

## Run modes and run time

| | `RUN_MODE = "smoke"` (default) | `RUN_MODE = "full"` |
|---|---|---|
| Purpose | Check that everything installs and runs | **Thesis results** |
| Data | 3,000-row stratified subsample | All 30,000 records |
| Cross-validation | 5 folds × 2 repeats | 10 folds × 5 repeats (50 held-out folds) |
| EBM | 2 outer bags (lighter, for speed) | InterpretML defaults (with `max_delta_step = 1.0`) |
| Time on a fast 2-CPU machine | about 9 minutes | about 9 hours (10.6 minutes per fold in testing) |
| Time on Colab's free CPU runtime | about 25 minutes | roughly 15–25 hours, over several sessions |
| Results folder | `results_smoke_v2/` | `results_full_v2/` |

In testing, a full-size fold took 10.6 minutes on a 2-CPU machine, against about 5 minutes for the first version of the design; the first full run took 7.2 hours, so plan for roughly twice that. The corrected design costs about three times as much as the first version, because each black box
is also cross-fitted five times inside every training fold and 24 surrogates are trained per fold (12 on out-of-fold
labels, 12 on in-sample labels for the comparison). Setting `COMPARE_LABEL_SOURCES = False` drops the in-sample
comparison and saves about a third of the time, but Chapter 5's comparison of label sources then has no evidence.

**Interrupted runs resume automatically.** Each fold is saved as soon as it finishes; in Colab it is saved to Google
Drive (`SAVE_TO_GOOGLE_DRIVE = True`, the default). If Colab disconnects, reopen the notebook and run all cells again:
finished folds are skipped and the run continues where it stopped. On a machine with more CPU cores,
`N_PARALLEL_FOLDS` (e.g. 4 on an 8-core machine) runs several folds at once.

## What the notebook implements

### Dataset (§3.4)

* *Default of Credit Card Clients* (Yeh, 2009; UCI ML Repository id 350, [doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H)):
  30,000 clients of a bank in Taiwan (April–September 2005), 23 explanatory variables, no missing values, 6,636
  defaults (22.1%).
* Downloaded automatically with `ucimlrepo`, with the original `.xls` from UCI as a fallback. The file is cached in
  `docc_interpretability/data/`, so later runs use exactly the same data. Offline, set `LOCAL_DATA_FILE` to a local
  copy (`.xls`, `.xlsx` or `.csv`).

### Preprocessing (§3.5): fitted on the training portion of each fold only

| Step | Implementation |
|---|---|
| Missing values | None present; no imputation |
| Category consolidation | EDUCATION codes 0, 5, 6 (345 records) → 4 "others"; MARRIAGE code 0 (54 records) → 3 "others" |
| Scaling | z-score (`StandardScaler`) for the 14 continuous and 6 ordinal repayment-status variables |
| Encoding | One-hot encoding of SEX, EDUCATION and MARRIAGE (29 model inputs in total) |
| Class imbalance | Balanced class weights for every model: each case of class *c* gets weight *n* / (2·*n*<sub>c</sub>) |

### Models (§3.6): no model is tuned

| Model | Family | Role | Implementation | Balanced weights via |
|---|---|---|---|---|
| L1-regularised logistic regression | Additive | Interpretable (conventional) | scikit-learn `LogisticRegression`, L1 penalty, C = 1.0 | `class_weight` |
| Explainable Boosting Machine (EBM) | Additive | Interpretable (flexible) | InterpretML `ExplainableBoostingClassifier`, `max_delta_step = 1.0` | `sample_weight` |
| Depth-limited CART | Tree-based | Interpretable (conventional) | `DecisionTreeClassifier`, max depth 4 | `class_weight` |
| GOSDT | Tree-based | Interpretable (flexible) | `gosdt` 1.0.4 with threshold guessing (no column elimination), max depth 4, regularisation 0.001 | `balance=True` |
| Random forest | Tree ensemble | Black box | `RandomForestClassifier`, library defaults | `class_weight` |
| Gradient boosting | Tree ensemble | Black box | `GradientBoostingClassifier`, library defaults | `sample_weight` |
| Multilayer perceptron | Neural network | Black box | `MLPClassifier`, library defaults | `sample_weight` |

The black boxes are **base-level** (library defaults); the interpretable models keep their defaults apart from the
limits that make them interpretable and the two pilot stability settings. Both sides therefore receive the same
tuning effort: none.

### Evaluation protocol and decisions (§3.7)

* **10 × 5 repeated stratified cross-validation**, using seeds 42–46 for the five repeats. Every model sees exactly the same splits.
* **Common review capacity.** In each fold every model ranks the held-out accounts by its predicted probability of
  default and flags the riskiest share *c*, where *c* is the training fold's default rate (about 22%). Ties at the
  cut-off are broken at random with fixed seeds. All hard decisions in the study use this rule.
* **Primary metric:** ROC-AUC. **Secondary metrics:** PR-AUC (average precision; its no-skill baseline is the default
  rate) and sensitivity at the review capacity. Precision, specificity and accuracy at the review capacity, and each
  model's own 0.5-rule sensitivity, are stored for reference.

### Fidelity (§3.8)

In each fold, every black box *B* is trained on the true labels and flags its riskiest *c* of the held-out accounts.
The surrogates' training labels are *B*'s **out-of-fold** flags inside the training fold: 5 stratified inner folds,
preprocessing refitted on each inner training part, each inner copy of *B* flagging the riskiest *c* of the part it
did not see. Each interpretable surrogate *S* is trained on these labels and flags its own riskiest *c* of the
held-out fold. On the held-out fold the notebook measures:

| Measure | Definition |
|---|---|
| Overall agreement | Share of accounts where *S* and *B* make the same decision |
| Error agreement | Among the accounts *B* gets wrong, the share where *S* makes the same (wrong) decision |
| Correct-case agreement | The same share among the accounts *B* gets right |
| Trivial baseline | Agreement of a "surrogate" that always returns *B*'s most common training label (not flagged); its error agreement is about 0.5 at this capacity |

As a comparison, the 12 surrogates are also trained on *B*'s in-sample flags (`COMPARE_LABEL_SOURCES = True`).

### Statistical analysis (§3.9)

The 50 fold results share training data, so they are not independent. Every mean and difference is therefore reported
with a **corrected resampled t** interval (Nadeau & Bengio, 2003, in the repeated cross-validation form of Bouckaert &
Frank, 2004), implemented by hand:

```math
\hat\sigma^2_{\mathrm{corr}} = \left(\frac{1}{J} + \frac{n_{\mathrm{test}}}{n_{\mathrm{train}}}\right) s^2,
\qquad \mathrm{CI}_{95\%} = \bar d \pm t_{J-1,\,0.975}\,\hat\sigma_{\mathrm{corr}}
```

Here *J* = 50 and *n*<sub>test</sub>/*n*<sub>train</sub> = 1/9. SQ1 differences are paired by fold (interpretable −
black box) and tested against zero, with Holm-adjusted *p*-values for the 12 comparisons of each metric (Holm, 1979).
A test of this kind cannot show equivalence, so the ROC-AUC table also marks, descriptively, whether each interval
rules out a deficit larger than `MATCH_MARGIN = 0.01`.

## Configuration

Settings are in the notebook's **Configuration** cell (Section 1), except `RUN_APPENDIX`, which is in the appendix
cell. The settings that affect the results are saved with them in `run_config.json`.

| Setting | Default | Meaning |
|---|---|---|
| `RUN_MODE` | `"smoke"` | `"smoke"` for a quick check or `"full"` for the thesis results |
| `BASE_SEED` | `42` | Seed for every model; the CV repeats use seeds 42–46 |
| `MAX_TREE_DEPTH` | `4` | Depth limit shared by CART and GOSDT |
| `LR_PARAMS` | `C=1.0`, liblinear | L1 logistic regression |
| `EBM_PARAMS` | `max_delta_step=1.0` | Pilot stability setting; otherwise InterpretML defaults |
| `GOSDT_PARAMS` | regularisation 0.001, 300 s time limit, 40 threshold stumps, no column elimination | GOSDT search settings |
| `REVIEW_CAPACITY` | `"training default rate"` | Share of accounts each model flags; a number such as `0.22` also works |
| `SURROGATE_TRAINING_LABELS` | `"out-of-fold"` | Main SQ2 analysis; `"in-sample"` reverses the roles of the two label sources |
| `INNER_SPLITS` | `5` | Inner folds used to cross-fit each black box inside the training fold |
| `COMPARE_LABEL_SOURCES` | `True` | Also train the surrogates on the other label source, for comparison |
| `SURROGATE_BALANCED_WEIGHTS` | `True` | Surrogates also use balanced weights, computed on the black-box labels |
| `MATCH_MARGIN` | `0.01` | Descriptive reading aid for SQ1 (not an equivalence test) |
| `N_PARALLEL_FOLDS` | `1` | Number of folds to run at once |
| `SAVE_TO_GOOGLE_DRIVE` | `True` | Colab only: keep data and results in Google Drive |
| `RESULTS_TAG` | `"v2"` | Suffix of the results folder |
| `LOCAL_DATA_FILE` | `""` | Optional path to a local copy of the dataset |
| `RUN_APPENDIX` | `True` | Fit each interpretable model once on all records and print it (illustration only) |

The notebook stores a fingerprint of the configuration and refuses to mix results from different settings in one
folder. To run a variant, change `RESULTS_TAG` first so its results go to a separate folder.

## Outputs

Results are written to `docc_interpretability/`. In Colab this folder is in *My Drive*; locally it is created next to the notebook.

```text
docc_interpretability/
├── data/default_of_credit_card_clients.csv     cached copy of the dataset
└── results_full_v2/                             (results_smoke_v2/ for smoke runs)
    ├── report_for_chapter4.md                   every table needed to update Chapter 4, in one file
    ├── run_config.json                          all settings, configuration fingerprint, data source
    ├── environment.json                         Python and package versions
    ├── folds/                                   one checkpoint file per fold (r1_f01.json … r5_f10.json)
    ├── tables/
    │   ├── per_fold_performance.csv             every model × fold: ROC-AUC, PR-AUC, sensitivity, …
    │   ├── per_fold_fidelity.csv                every surrogate × black box × label source × fold
    │   ├── table_performance(_formatted).csv    mean and 95% CI per model and metric
    │   ├── table_reference_own_rule.csv         review capacity versus each model's own 0.5 rule
    │   ├── table_sq1_differences.csv            SQ1: interpretable − black box, CI, t, p, Holm p, margin check
    │   ├── table_sq2_fidelity(_formatted).csv   SQ2: agreement, error agreement, vs. baseline (out-of-fold labels)
    │   ├── table_sq2_black_box_context.csv      error rates and training labels of each black box
    │   ├── table_sq2_label_source_comparison.csv  in-sample minus out-of-fold fidelity, with CIs
    │   └── table_model_size.csv                 size of every interpretable model and surrogate
    └── figures/                                 PNG (300 dpi) and PDF
        ├── fig1_performance                     per-model performance across folds
        ├── fig2_sq1_roc_auc_differences         SQ1 forest plot
        └── fig3_sq2_fidelity                    SQ2 agreement vs. trivial baseline
```

If you run the notebook locally inside this repository, add `docc_interpretability/` to `.gitignore` unless you want
to commit the data copy and checkpoint files.

## Reproducibility

* **Pinned research packages:** scikit-learn 1.7.2, interpret-core 0.7.8 (InterpretML), gosdt 1.0.4, ucimlrepo 0.0.7
  and xlrd 2.0.2. The notebook installs these itself. `requirements.txt` also pins numpy 2.0.2, pandas 2.2.2,
  scipy 1.16.3 and matplotlib 3.10.0, matching Colab's 2026.07 runtime.
* **Fixed seeds** for every model, every split and every tie-break at the review-capacity cut-off.
* **Recorded run details:** each run saves its package versions, a SHA-256 hash of the data and a configuration fingerprint.
* **Tested:** version 2 was run end to end in smoke mode, and one full-size fold was timed, with Python 3.12.3 and the
  pinned packages on a 2-CPU Linux machine.

## Data licence and intended use

The dataset was created by I-Cheng Yeh and is available from the UCI Machine Learning Repository under a
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence. It describes credit-card clients in Taiwan in 2005.
This project uses it **only as a methodological benchmark** for comparing model performance and surrogate fidelity.
The results are not evidence about current credit-risk practice and must not be used to support lending decisions.

## References

* Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of significance tests for comparing learning algorithms. In *Advances in Knowledge Discovery and Data Mining (PAKDD 2004)*, LNCS 3056. Springer. https://doi.org/10.1007/978-3-540-24775-3_3
* Craven, M. W., & Shavlik, J. W. (1996). Extracting tree-structured representations of trained networks. *Advances in Neural Information Processing Systems, 8*, 24–30.
* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70.
* Lin, J., Zhong, C., Hu, D., Rudin, C., & Seltzer, M. (2020). Generalized and scalable optimal sparse decision trees. *Proceedings of the 37th International Conference on Machine Learning*, PMLR 119, 6150–6160.
* McTavish, H., Zhong, C., Achermann, R., Karimalis, I., Chen, J., Rudin, C., & Seltzer, M. (2022). Fast sparse decision tree optimization via reference ensembles. *Proceedings of the AAAI Conference on Artificial Intelligence, 36*(9), 9604–9613. https://doi.org/10.1609/aaai.v36i9.21194
* Molnar, C. (2022). *Interpretable machine learning* (2nd ed.). https://christophm.github.io/interpretable-ml-book
* Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281. https://doi.org/10.1023/A:1024068626366
* Nori, H., Jenkins, S., Koch, P., & Caruana, R. (2019). InterpretML: A unified framework for machine learning interpretability. *arXiv:1909.09223*.
* Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
* Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence, 1*(5), 206–215. https://doi.org/10.1038/s42256-019-0048-x
* Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
* Yeh, I.-C. (2009). *Default of credit card clients* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
* Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications, 36*(2), 2473–2480. https://doi.org/10.1016/j.eswa.2007.12.020
