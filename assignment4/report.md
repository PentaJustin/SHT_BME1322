# Medical Data Classification and Regression

WangYihao 2023531015

## 1. Overall design and evaluation

The experiment uses 303 Cleveland records with 13 numeric input columns. Classification predicts $y=\mathbf1[\mathrm{num}>0]$; regression predicts the original grade $\mathrm{num}\in\{0,1,2,3,4\}$. Binary classification addresses disease presence, while regression retains severity information. Treating grades as regression targets assumes equally spaced levels; a five-class formulation would instead require class probabilities and a different loss.

`classify.py` implements the two SVM experiments, `regress.py` handles tree complexity and linear regularization, and `ablations.py` performs the controls. `common.py` validates data and evaluates fold-local pipelines. `main.py` runs these modules and reproduces the figures and tables.

The supplied five test groups contain 61, 61, 61, 60, and 60 rows. Each row is held out exactly once. Within each training fold, missing inputs are replaced by training medians. SVM and linear-regression inputs are then standardized using training means and population standard deviations. Tree inputs remain in their original units. The eight discrete fields retain their supplied numeric codes to reproduce the baseline. This imposes artificial ordering and distances on nominal categories, which limits interpretation.

All random model seeds are 42. The single-split control alone uses split seeds 0–9, with the tree seed still 42. SVM AUC uses `decision_function`, never predicted labels. Main metrics are unweighted means of the five fold metrics. Regression RMSE is $\sqrt{\frac15\sum_k\mathrm{MSE}_k}$, matching the reference implementation. Confusion matrices pool the 303 held-out decisions; their counts need not reproduce an unweighted fold average exactly.

Parameter scans choose maximum mean AUC for SVMs and maximum mean R² for regressors, with the first candidate retained on an exact tie. The scan maxima are exploratory because the same folds guide selection. A separate nested check preserves the five outer groups and tunes using only the remaining four groups, each held out once internally. Imputation, scaling, and pruning paths are fitted inside each inner training set. This checks sensitivity to tuning without creating a new random partition. There is no independent external test cohort.

## 2. Data exploration

| Feature | Type | Unit / representation | Observed range | Missing |
| --- | --- | --- | --- | --- |
| age | continuous | years | 29–77 | 0 |
| sex | coded discrete | numeric code | 0–1 | 0 |
| cp | coded discrete | numeric code | 1–4 | 0 |
| trestbps | continuous | mm Hg | 94–200 | 0 |
| chol | continuous | mg/dl | 126–564 | 0 |
| fbs | coded discrete | numeric code | 0–1 | 0 |
| restecg | coded discrete | numeric code | 0–2 | 0 |
| thalach | continuous | bpm | 71–202 | 0 |
| exang | coded discrete | numeric code | 0–1 | 0 |
| oldpeak | continuous | ST depression | 0–6.2 | 0 |
| slope | coded discrete | numeric code | 1–3 | 0 |
| ca | coded discrete | numeric code | 0–3 | 4 |
| thal | coded discrete | numeric code | 3–7 | 2 |

Grade counts are 0: 164, 1: 55, 2: 36, 3: 35, 4: 13. There are 139 positive cases (45.9%), 206 male and 97 female records. The six missing cells occur in `ca` (four) and `thal` (two). Training-fold medians retain all rows without using held-out values.

![Label distribution](figures/label_distribution.png)

![Exercise ST depression by grade](figures/feature_relationship.png)

The grade distribution is uneven, especially at grade 4. ST-depression distributions overlap across grades despite a general upward shift. A single feature therefore cannot identify every positive case.

## 3. Baseline reproduction

The unchanged supplied `baselines.py` runs independently from the experiment modules. The table compares its fixed-setting metrics with a separate implementation that fits each fold once and computes all metrics from that fit. Lasso uses a tighter solver tolerance for its coefficient diagnostic; its tiny numerical difference is retained.

| Method | Metric | Reference | Reproduction | Difference |
| --- | --- | --- | --- | --- |
| SVM (linear) | accuracy | 0.834863 | 0.834863 | +0.00000039 |
| SVM (linear) | precision | 0.836711 | 0.836711 | +0.00000026 |
| SVM (linear) | recall | 0.798413 | 0.798413 | -0.00000030 |
| SVM (linear) | f1 | 0.815262 | 0.815262 | +0.00000002 |
| SVM (linear) | auc | 0.910463 | 0.910463 | +0.00000001 |
| SVM (RBF) | accuracy | 0.838087 | 0.838087 | +0.00000043 |
| SVM (RBF) | precision | 0.852606 | 0.852606 | +0.00000013 |
| SVM (RBF) | recall | 0.783862 | 0.783862 | +0.00000043 |
| SVM (RBF) | f1 | 0.815278 | 0.815278 | +0.00000012 |
| SVM (RBF) | auc | 0.897508 | 0.897508 | -0.00000043 |
| Regression Tree (d=3) | r2 | 0.292150 | 0.292150 | -0.00000016 |
| Regression Tree (d=3) | mae | 0.712077 | 0.712077 | -0.00000014 |
| Regression Tree (d=3) | rmse | 1.013903 | 1.013903 | +0.00000036 |
| Ridge (alpha=1) | r2 | 0.522760 | 0.522760 | -0.00000050 |
| Ridge (alpha=1) | mae | 0.634785 | 0.634785 | +0.00000033 |
| Ridge (alpha=1) | rmse | 0.842275 | 0.842275 | +0.00000029 |
| Lasso (alpha=0.01) | r2 | 0.525461 | 0.525461 | -0.00000046 |
| Lasso (alpha=0.01) | mae | 0.632992 | 0.632995 | +0.00000329 |
| Lasso (alpha=0.01) | rmse | 0.840237 | 0.840238 | +0.00000083 |

The largest absolute discrepancy is 0.00000329, within the 0.01 tolerance.

## 4. Classification

The linear SVM learns a margin-based score. With labels $t_i\in\{-1,+1\}$, its soft-margin objective is $\frac12\lVert w\rVert^2+C\sum_i\xi_i$. A larger $C$ penalizes margin violations more strongly and weakens regularization; it also enlarges the dual bounds $0\leq\alpha_i\leq C$. The RBF kernel uses $K(x,x')=\exp(-\gamma\lVert x-x'\rVert^2)$, allowing a nonlinear score through local similarity.

### 4.1 Main comparison

Each metric cell shows **baseline / selected**. Precision, recall, and F1 in this table refer to the positive class.

| Model | Baseline (fixed) | Selected (scan) | Accuracy B/S | Precision B/S | Recall B/S | F1 B/S | AUC B/S |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Linear SVM | C=1 | C=0.01 | 0.8349 / 0.8448 | 0.8367 / 0.8665 | 0.7984 / 0.7841 | 0.8153 / 0.8219 | 0.9105 / 0.9112 |
| RBF SVM | C=1, gamma=scale | C=100, gamma=0.001 | 0.8381 / 0.8382 | 0.8526 / 0.8425 | 0.7839 / 0.7984 | 0.8153 / 0.8181 | 0.8975 / 0.9100 |
| Majority predictor | training majority | same rule | 0.5413 / 0.5413 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.5000 / 0.5000 |

The table shows that linear SVM slightly leads on selected AUC (0.9112 versus 0.9100), while both greatly exceed majority-only accuracy 0.5413 and AUC 0.5. The AUC difference is 0.0011; these folds do not establish a statistically reliable superiority.

### 4.2 Parameter scans

| Linear C | Training AUC | Validation AUC | Validation accuracy |
| --- | --- | --- | --- |
| 0.0001 | 0.9114 | 0.9079 | 0.5413 |
| 0.0010 | 0.9115 | 0.9079 | 0.7098 |
| 0.0100 | 0.9169 | 0.9112 | 0.8448 |
| 0.1000 | 0.9213 | 0.9074 | 0.8448 |
| 1.0000 | 0.9238 | 0.9105 | 0.8349 |
| 10.0000 | 0.9232 | 0.9081 | 0.8250 |
| 100.0000 | 0.9232 | 0.9081 | 0.8250 |

The chosen linear value is C=0.01. Its AUC range across all seven C values is 0.0038, so there is a broad ranking plateau. Increasing C does not monotonically improve generalization.

![SVM validation and training grids](figures/svm_grid.png)

![SVM capacity scans](figures/svm_capacity.png)

| gamma | Train AUC at C=1 | CV AUC at C=1 | Gap | Best C in this column | Best CV AUC |
| --- | --- | --- | --- | --- | --- |
| scale | 0.9636 | 0.8975 | 0.0661 | 0.1000 | 0.9038 |
| 0.0001 | 0.9115 | 0.9077 | 0.0039 | 1000.0000 | 0.9090 |
| 0.0010 | 0.9126 | 0.9068 | 0.0058 | 100.0000 | 0.9100 |
| 0.0100 | 0.9229 | 0.9086 | 0.0143 | 1.0000 | 0.9086 |
| 0.1000 | 0.9758 | 0.8995 | 0.0763 | 0.1000 | 0.9002 |
| 1.0000 | 1.0000 | 0.8044 | 0.1956 | 0.1000 | 0.8059 |
| 10.0000 | 1.0000 | 0.7120 | 0.2880 | 10.0000 | 0.7142 |

The RBF grid scans C = 0.01, 0.1, 1, 10, 100, 1000 and the seven gamma settings shown above. Its selected setting is C=100, gamma=0.001. Extending beyond C=100 and gamma=0.001 did not improve the maximum in this grid. Large gamma fits training ranks perfectly while validation ranks deteriorate. A small gamma gives a smoother score and closes the gap with the linear kernel.

### 4.3 Per-class metrics and operating point

| Model | Class | Accuracy | Precision | Recall | F1 | AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Linear baseline | 0 | 0.8349 | 0.8375 | 0.8663 | 0.8505 | 0.9105 |
| Linear baseline | 1 | 0.8349 | 0.8367 | 0.7984 | 0.8153 | 0.9105 |
| Linear selected | 0 | 0.8448 | 0.8318 | 0.8966 | 0.8622 | 0.9112 |
| Linear selected | 1 | 0.8448 | 0.8665 | 0.7841 | 0.8219 | 0.9112 |
| RBF baseline | 0 | 0.8381 | 0.8302 | 0.8845 | 0.8557 | 0.8975 |
| RBF baseline | 1 | 0.8381 | 0.8526 | 0.7839 | 0.8153 | 0.8975 |
| RBF selected | 0 | 0.8382 | 0.8387 | 0.8723 | 0.8541 | 0.9100 |
| RBF selected | 1 | 0.8382 | 0.8425 | 0.7984 | 0.8181 | 0.9100 |

Class-0 AUC uses reversed labels and reversed continuous scores, giving the same AUC as class 1. One-versus-rest accuracy is also identical for the two classes in a binary problem. Class-1 recall is sensitivity; class-0 recall is specificity. Precision conditions on predicted positives and therefore differs from sensitivity.

The selected linear model has sensitivity 0.7841 and specificity 0.8966. The selected RBF model has sensitivity 0.7984 and specificity 0.8723. Their default decision rules miss positive cases even though AUC is high; clinical screening would require an explicit false-negative cost and separate threshold validation.

![Held-out confusion matrices](figures/confusion_matrices.png)

### 4.4 Tuning check inside the fixed folds

| Model | Scan maximum AUC | Nested AUC | Nested accuracy | Nested F1 |
| --- | --- | --- | --- | --- |
| Linear SVM | 0.9112 | 0.9043 | 0.7357 | 0.5034 |
| RBF SVM | 0.9100 | 0.8977 | 0.7980 | 0.6716 |

| Outer fold | Linear selected C | Predicted positives | Largest decision score | RBF selected parameters |
| --- | --- | --- | --- | --- |
| 0 | 0.01 | 27 | 2.3735 | C=100, gamma=0.001 |
| 1 | 0.1 | 23 | 3.4618 | C=0.1, gamma=scale |
| 2 | 0.0001 | 0 | -0.8716 | C=100, gamma=0.0001 |
| 3 | 0.0001 | 0 | -0.8450 | C=0.01, gamma=0.0001 |
| 4 | 0.01 | 23 | 1.9936 | C=100, gamma=0.0001 |

AUC-only selection can choose a very small C with useful ranking but a poor zero-threshold decision. In two outer folds the linear model predicts no positives, despite nontrivial AUC. This explains its lower nested accuracy and F1. The ranking conclusion must therefore remain separate from default-threshold performance. No threshold was adjusted using these outer labels.

## 5. Regression

### 5.1 Main comparison

| Model | Baseline (fixed) | Selected (scan) | R² B/S | MAE B/S | RMSE B/S |
| --- | --- | --- | --- | --- | --- |
| Tree | depth=3 | depth=3 | 0.2921 / 0.2921 | 0.7121 / 0.7121 | 1.0139 / 1.0139 |
| Ridge | alpha=1 | alpha=10 | 0.5228 / 0.5243 | 0.6348 / 0.6338 | 0.8423 / 0.8411 |
| Lasso diagnostic | alpha=0.01 | alpha=0.01 | 0.5255 / 0.5255 | 0.6330 / 0.6330 | 0.8402 / 0.8402 |
| Training-mean predictor | training-fold mean | same rule | -0.0117 / -0.0117 | 1.0148 / 1.0148 | 1.2288 / 1.2288 |

The table shows that ridge is the stronger main regressor: R² increases by 0.5360 over the fitted mean reference and MAE falls by 0.3810. Lasso is a coefficient diagnostic with nearly the same performance, rather than a large improvement over ridge.

The mean reference has slightly negative test R², not exactly zero. For a test fold, $R^2=1-\sum_i(y_i-\hat y_i)^2/\sum_i(y_i-\bar y_{\mathrm{test}})^2$. A constant fitted on training rows need not equal the test mean. Exactly zero would require the unavailable test-mean oracle, so the reference is fitted separately in each training fold.

### 5.2 Depth and cost-complexity pruning

| Depth limit | Fitted depth (mean) | Leaves (mean) | Rows/leaf (mean) | Train R² | CV R² | MAE | RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.0000 | 2.0000 | 121.2000 | 0.2697 | 0.1472 | 0.8703 | 1.1237 |
| 2 | 2.0000 | 4.0000 | 60.6000 | 0.4368 | 0.2152 | 0.7645 | 1.0709 |
| 3 | 3.0000 | 8.0000 | 30.3000 | 0.5683 | 0.2921 | 0.7121 | 1.0139 |
| 4 | 4.0000 | 15.8000 | 15.3517 | 0.6819 | 0.2842 | 0.6939 | 1.0231 |
| 5 | 5.0000 | 27.6000 | 8.8100 | 0.7817 | 0.1769 | 0.7170 | 1.0912 |
| 6 | 6.0000 | 40.8000 | 6.0089 | 0.8568 | 0.1306 | 0.7192 | 1.1287 |
| 7 | 7.0000 | 54.6000 | 4.4995 | 0.9186 | 0.0805 | 0.7234 | 1.1649 |
| 8 | 8.0000 | 67.4000 | 3.6326 | 0.9598 | 0.0795 | 0.7232 | 1.1704 |
| 9 | 9.0000 | 75.8000 | 3.2127 | 0.9855 | 0.0836 | 0.7210 | 1.1642 |
| 10 | 10.0000 | 80.4000 | 3.0279 | 0.9943 | -0.0078 | 0.7571 | 1.2154 |
| None | 11.4000 | 82.8000 | 2.9383 | 1.0000 | 0.0034 | 0.7491 | 1.2092 |

The best depth limit is 3. Unrestricted trees average 82.8 leaves and only 2.94 training rows per leaf, with 39.8 singleton leaves. They fit training grades exactly but obtain CV R² 0.0034. A prediction then depends on very few observations, making leaf means sensitive to sample composition and extreme grades.

Pre-pruning stops growth at a depth limit. Cost-complexity pruning grows a full tree and penalizes $R_\alpha(T)=R(T)+\alpha|\mathcal L(T)|$. The alpha sequence comes from `cost_complexity_pruning_path`. To avoid using test labels to define candidate alphas, each training fold generates its own path. A shared fractional path position $q$ selects index $\mathrm{round}(q(L-1))$ from that path; the selected alpha is an actual path value. Thus q=0 is unpruned and q=1 is the root-only tree. This is a training-dependent pruning rule, not a single globally fixed alpha.

| Path position q | Fold alpha range | Leaves (mean) | Depth (mean) | CV R² | MAE | RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0000 | 0.00000–0.00000 | 82.8000 | 11.4000 | 0.0034 | 0.7491 | 1.2092 |
| 0.2500 | 0.00274–0.00310 | 57.8000 | 10.6000 | 0.0664 | 0.7472 | 1.1707 |
| 0.5000 | 0.00482–0.00644 | 40.2000 | 9.0000 | 0.1539 | 0.7166 | 1.1184 |
| 0.6500 | 0.00861–0.01235 | 27.4000 | 7.6000 | 0.1672 | 0.7174 | 1.1030 |
| 0.7500 | 0.01399–0.01715 | 19.2000 | 7.0000 | 0.1657 | 0.7393 | 1.0954 |
| 0.8000 | 0.01722–0.02434 | 14.8000 | 5.6000 | 0.2440 | 0.7085 | 1.0431 |
| 0.8500 | 0.02296–0.02706 | 11.2000 | 4.8000 | 0.2499 | 0.7142 | 1.0386 |
| 0.9000 | 0.03156–0.03951 | 7.4000 | 4.0000 | 0.2360 | 0.7440 | 1.0510 |
| 0.9500 | 0.05688–0.07919 | 4.4000 | 2.8000 | 0.2321 | 0.7595 | 1.0605 |
| 1.0000 | 0.33872–0.46043 | 1.0000 | 0.0000 | -0.0117 | 1.0148 | 1.2288 |

Best post-pruning uses q=0.85 and reaches R² 0.2499, compared with 0.2921 for depth-limited pre-pruning. Post-pruning substantially improves on the full tree but does not surpass the best depth limit here. Looking ahead through a full tree can preserve useful later splits, but this experiment does not establish a universal post-pruning advantage.

![Tree depth, leaf size, and pruning](figures/tree_complexity.png)

![A pruned tree for interpretation](figures/pruned_tree.png)

For interpretation, the selected pruning rule is refitted on all 303 rows, giving alpha 0.01799, 16 leaves, and depth 6. This visualization is not a held-out evaluation. Its root splits `thal <= 4.5`, separating the normal code 3 from abnormal codes 6/7. On the normal branch, `ca <= 0.5` separates zero visible vessels from at least one. On the abnormal branch, `oldpeak <= 0.7` separates smaller from larger exercise ST depression. These are associations in coded measurements, and the use of `ca`/`thal` also exposes the mismatch with an inexpensive pre-angiography screening scenario.

### 5.3 Ridge and the Lasso diagnostic

Ridge minimizes $\lVert y-Zw-b\rVert^2+\alpha\lVert w\rVert_2^2$, with standardized inputs Z and an unpenalized intercept. Here code `alpha` corresponds to the lecture's ridge regularization parameter $\lambda$. The small-alpha solution approximates ordinary least squares. Lasso instead uses scikit-learn's $\lVert y-Zw-b\rVert^2/(2n)+\alpha\lVert w\rVert_1$; therefore the same numeric alpha does not mean the same strength across Ridge and Lasso. The two implementations must not be compared by alpha alone.

| Ridge alpha | Train R² | CV R² | MAE | RMSE |
| --- | --- | --- | --- | --- |
| 1e-06 | 0.5718 | 0.5225 | 0.6349 | 0.8424 |
| 0.01 | 0.5718 | 0.5225 | 0.6349 | 0.8424 |
| 0.1 | 0.5718 | 0.5226 | 0.6349 | 0.8424 |
| 1 | 0.5718 | 0.5228 | 0.6348 | 0.8423 |
| 10 | 0.5715 | 0.5243 | 0.6338 | 0.8411 |
| 100 | 0.5560 | 0.5202 | 0.6393 | 0.8466 |
| 1000 | 0.3576 | 0.3433 | 0.8080 | 0.9938 |
| 10000 | 0.0698 | 0.0586 | 0.9754 | 1.1863 |

The selected alpha is 10. Relative to alpha=1e-06, the R² gain is only 0.0018. Moderate regularization has a small benefit with 13 features, while very strong penalties introduce visible bias.

| Feature | OLS coefficient | Selected ridge | Lasso alpha=0.1 | Lasso selected folds /5 |
| --- | --- | --- | --- | --- |
| age | -0.0725 | -0.0628 | 0.0000 | 0 |
| sex | 0.0907 | 0.0916 | 0.0050 | 3 |
| cp | 0.1953 | 0.1929 | 0.1405 | 5 |
| trestbps | 0.0762 | 0.0732 | 0.0000 | 0 |
| chol | 0.0090 | 0.0095 | 0.0000 | 0 |
| fbs | -0.0199 | -0.0177 | 0.0000 | 0 |
| restecg | 0.0920 | 0.0901 | 0.0199 | 5 |
| thalach | -0.1222 | -0.1206 | -0.0704 | 5 |
| exang | 0.1155 | 0.1165 | 0.0957 | 5 |
| oldpeak | 0.2152 | 0.2132 | 0.2169 | 5 |
| slope | 0.1026 | 0.1028 | 0.0513 | 5 |
| ca | 0.4031 | 0.3894 | 0.3336 | 5 |
| thal | 0.2571 | 0.2523 | 0.2582 | 5 |

These coefficients are descriptive refits on all rows; prediction metrics still use held-out fits. Each coefficient multiplies one standardized coded feature, and the fitted intercept is 0.9373. `ca`, `thal`, and `oldpeak` have comparatively large positive ridge coefficients. Coefficients are conditional associations, not causal or calibrated clinical effects.

| Lasso alpha | CV R² | MAE | RMSE | Exact-zero coefficients (full fit) | Exact-zero range across folds |
| --- | --- | --- | --- | --- | --- |
| 0.001 | 0.5229 | 0.6346 | 0.8421 | 0 | 0–1 |
| 0.01 | 0.5255 | 0.6330 | 0.8402 | 1 | 0–2 |
| 0.1 | 0.5077 | 0.6413 | 0.8588 | 4 | 4–5 |
| 0.3 | 0.3773 | 0.7761 | 0.9682 | 7 | 7–8 |
| 1 | -0.0117 | 1.0148 | 1.2288 | 13 | 13–13 |
| 10 | -0.0117 | 1.0148 | 1.2288 | 13 | 13–13 |

None of the ridge coefficients is exactly zero at the scanned penalties, while Lasso removes features exactly. With alpha=1, every Lasso fold has 13 zero coefficients and reproduces the training-mean predictor, including its slightly negative test R². L2 regularization discourages large coefficients without promoting exact sparsity; it does not mathematically rule out zero coefficients for every possible dataset.

![Regularization scans and coefficients](figures/regularization.png)

![Coded-feature correlations](figures/feature_correlations.png)

| Feature pair | Pearson r |
| --- | --- |
| slope / oldpeak | 0.5775 |
| thalach / age | -0.3938 |
| slope / thalach | -0.3856 |
| exang / cp | 0.3841 |
| thal / sex | 0.3809 |

The largest absolute pairwise correlation is 0.5775, so these inputs are not uniformly highly collinear. At Lasso alpha=0.1, selection varies across folds for sex. This is consistent with sensitivity to sample composition, but it does not isolate correlation as its cause or demonstrate random selection among nearly duplicate predictors.

### 5.4 Metric disagreement and tuning sensitivity

| Depth | R² | MAE | Rows with absolute error >1 | Share of squared error | Share of absolute error |
| --- | --- | --- | --- | --- | --- |
| 3 | 0.2921 | 0.7121 | 73 | 0.8398 | 0.6116 |
| 4 | 0.2842 | 0.6939 | 67 | 0.8252 | 0.6003 |

Depth-limit ranking by decreasing R²: 3 > 4 > 2 > 5 > 1 > 6 > 9 > 7 > 8 > None > 10.

Depth-limit ranking by increasing MAE: 4 < 3 < 5 < 6 < 9 < 8 < 7 < None < 10 < 2 < 1.

Depth 3 wins by R², whereas depth 4 wins by MAE. R² and RMSE emphasize large mistakes through squaring; MAE gives each error linear weight. For depth 3, zero-based row 161 has true grade 4 and prediction 0.2049, an error of 3.7951. Its squared contribution equals about 14.40 unit-sized errors. R² is the primary tuning criterion here because large grade errors are costly. Switching to MAE changes the preferred depth from 3 to 4; it does not change ridge's advantage among the two main regressor families.

| Main regressor | Scan maximum R² | Nested R² | Nested MAE | Nested RMSE |
| --- | --- | --- | --- | --- |
| Tree | 0.2921 | 0.1985 | 0.7534 | 1.0850 |
| Ridge | 0.5243 | 0.5243 | 0.6338 | 0.8411 |

Nested tuning selects ridge alpha=10 in every outer fold. Tree complexity choices vary, and their outer R² is lower than the scan maximum. The ridge/tree ordering survives this check.

## 6. Ablations and controls

### 6.1 Removing ca and thal

| Model / settings | Metric | 13 features | Without ca/thal | Change |
| --- | --- | --- | --- | --- |
| Linear SVM baseline | AUC | 0.9105 | 0.8559 | -0.0546 |
| RBF SVM baseline | AUC | 0.8975 | 0.8631 | -0.0344 |
| Tree baseline | R² | 0.2921 | 0.3376 | +0.0455 |
| Ridge baseline | R² | 0.5228 | 0.3861 | -0.1367 |
| Linear SVM selected | AUC | 0.9112 | 0.8657 | -0.0455 |
| RBF SVM selected | AUC | 0.9100 | 0.8596 | -0.0504 |
| Tree selected | R² | 0.2921 | 0.3376 | +0.0455 |
| Ridge selected | R² | 0.5243 | 0.3885 | -0.1359 |

Hyperparameter rules stay fixed rather than being retuned after removal. For default RBF, gamma='scale' is recomputed from the remaining training features; numeric gamma stays fixed in the selected RBF model. The two SVMs and ridge lose predictive information, but the depth-3 tree improves. Removing strong but unstable greedy split candidates can simplify a small tree; this is a mechanism consistent with the result, rather than proof of one causal explanation. Both columns require angiography or costly perfusion assessment, so their availability must match the intended decision time. A low-cost pre-angiography model should exclude them regardless of a higher retrospective score.

![Feature removal control](figures/feature_ablation.png)

### 6.2 Standardization

| Kernel / units | AUC at C=1 | Best scanned C | Best scanned AUC |
| --- | --- | --- | --- |
| linear_scaled | 0.9105 | 0.0100 | 0.9112 |
| linear_raw | 0.9087 | 1.0000 | 0.9087 |
| rbf_scaled | 0.8975 | 0.1000 | 0.9038 |
| rbf_raw | 0.7498 | 1000.0000 | 0.8967 |

The linear comparison uses the same C grid from 0.00001 to 1 in both unit systems; the RBF comparison uses 0.01 through 1000 with gamma='scale'. Best C shifts from 0.01 to 1 for linear SVM, and from 0.1 to 1000 for RBF. The unscaled optima lie at upper grid boundaries, so these are best scanned values rather than proven global optima. At C=1, unscaled RBF is particularly poor; increasing C recovers much of the loss but changes the margin tradeoff. Standardization affects the geometry of both distances and regularization. Tree splits depend on ordered feature thresholds, so an increasing affine transformation preserves their partitions; the depth-3 tree's held-out predictions were identical with and without scaling.

![C scans with and without scaling](figures/scaling.png)

### 6.3 One split versus fixed five folds

| 80/20 split seed | R² | MAE | RMSE |
| --- | --- | --- | --- |
| 0 | 0.1365 | 0.7531 | 1.0750 |
| 1 | 0.1910 | 0.7888 | 1.0889 |
| 2 | 0.3151 | 0.6036 | 0.8548 |
| 3 | 0.1676 | 0.8426 | 1.2613 |
| 4 | 0.1175 | 0.8434 | 1.1907 |
| 5 | 0.2900 | 0.6634 | 0.9362 |
| 6 | 0.1428 | 0.7256 | 1.0538 |
| 7 | 0.1544 | 0.7729 | 1.0725 |
| 8 | 0.1771 | 0.7203 | 1.0193 |
| 9 | -0.2008 | 0.8444 | 1.1415 |

The ten R² values range from -0.2008 to 0.3151, with mean 0.1491 and sample standard deviation 0.1390 (ddof=1). The fixed-fold depth-3 mean is 0.2921. A single split can make the same model appear substantially better or even worse than a constant. These ten overlapping holdouts are a sensitivity check, not independent replications or a confidence interval.

### 6.4 Adding quadratic features

| Quadratic ridge alpha | CV R² | MAE | RMSE |
| --- | --- | --- | --- |
| 1.0000 | 0.0505 | 0.8862 | 1.1700 |
| 10.0000 | 0.1822 | 0.8189 | 1.0882 |
| 100.0000 | 0.3788 | 0.7139 | 0.9551 |
| 1000.0000 | 0.3707 | 0.7806 | 0.9709 |
| 10000.0000 | 0.0944 | 0.9607 | 1.1636 |

Quadratic expansion produces 104 nonconstant columns from 13 inputs. The pipeline imputes and standardizes original inputs, expands degree-2 terms, standardizes the expanded terms, then fits ridge. Every step remains fold-local. The best scanned penalty is 100, with R² 0.3788, below linear ridge's 0.5243. Extra capacity therefore harms validation performance in this experiment even with stronger regularization. This resembles deep-tree variance growth, although the models and their regularization mechanisms differ.

![Split sensitivity and quadratic capacity](figures/split_and_capacity.png)

## 7. Discussion questions

### 1. Linear or RBF kernel?

The selected linear SVM reaches AUC 0.9112, compared with 0.9100 for the selected RBF SVM. At the fixed baseline settings, their AUCs are 0.9105 and 0.8975, respectively. RBF tuning adds 0.0125, whereas replacing the baseline linear kernel with the default RBF kernel changes AUC by -0.0130, so appropriate tuning helps more than that increase in flexibility. The small remaining difference suggests that a nearly linear ranking already captures much useful structure, without establishing a truly linear data-generating mechanism. With C=1 and gamma=10, training AUC is 1.0000 but validation AUC falls to 0.7120. In $K(x,x')=\exp(-\gamma\lVert x-x'\rVert^2)$, large gamma makes similarities vanish outside tiny neighborhoods, allowing training examples to become isolated islands. Nested confirmation gives linear/RBF AUCs 0.9043/0.8977; these fixed-fold comparisons support a cautious preference rather than a universal ranking.

### 2. Do the two task lines agree?

Ridge reaches R² 0.5243, MAE 0.6338, while the selected tree reaches R² 0.2921, MAE 0.7121. The classification comparison also favors the linear kernel slightly, with AUC 0.9112 against 0.9100. Quadratic ridge reaches only R² 0.3788, despite scanning stronger penalties. Both task lines therefore suggest that flexible nonlinear fits add variance faster than useful information on these 303 records. This agreement concerns stable predictive structure, while ordinal numeric coding and the small sample constrain its interpretation. The feature ablation is model dependent: removing ca/thal changes the selected tree's R² from 0.2921 to 0.3376, while ridge falls to 0.3885. Classification accuracy and regression R² measure different targets, so their numerical magnitudes cannot establish which task is easier.

### 3. Can regression serve as classification?

The selected ridge predictions achieve classification AUC 0.9099, close to the selected linear SVM's 0.9112. At threshold 0.5, ridge gives accuracy 0.7756 and F1 0.7894, below the SVM's 0.8448 and 0.8219. At threshold 1.0, ridge instead gives accuracy 0.8513 and F1 0.8283, exceeding those SVM values on these folds. Thus an inferior fixed-threshold classifier can remain a competitive ranker, and the comparison depends on the decision rule. Across thresholds 0.3, 0.5, 0.7, and 1.0, ridge's continuous-score AUC stays 0.9099 because thresholding does not enter that calculation. The relation $E[\mathrm{num}\mid X]=P(\mathrm{num}>0\mid X)E[\mathrm{num}\mid\mathrm{num}>0,X]$ explains why severity predictions can rank disease presence, while also allowing severity among positive cases to distort that ranking. Squared-error fitting gives severe grades more influence and does not produce calibrated disease probabilities or optimize the binary boundary. These threshold comparisons are descriptive; choosing a deployment threshold would require training-only validation and an explicit cost tradeoff.

The following table uses held-out regression predictions directly as AUC scores and applies each listed threshold only for classification decisions.

| Regressor | Threshold (>t) | Continuous-score AUC | Accuracy | F1 | Sensitivity | Specificity |
| --- | --- | --- | --- | --- | --- | --- |
| Ridge | 0.3000 | 0.9099 | 0.7228 | 0.7605 | 0.9569 | 0.5252 |
| Ridge | 0.5000 | 0.9099 | 0.7756 | 0.7894 | 0.9140 | 0.6593 |
| Ridge | 0.7000 | 0.9099 | 0.8215 | 0.8183 | 0.8704 | 0.7809 |
| Ridge | 1.0000 | 0.9099 | 0.8513 | 0.8283 | 0.7841 | 0.9089 |
| Tree | 0.3000 | 0.8255 | 0.7162 | 0.7360 | 0.8624 | 0.5919 |
| Tree | 0.5000 | 0.8255 | 0.7952 | 0.7751 | 0.7762 | 0.8116 |
| Tree | 0.7000 | 0.8255 | 0.7919 | 0.7700 | 0.7688 | 0.8116 |
| Tree | 1.0000 | 0.8255 | 0.7820 | 0.7479 | 0.7045 | 0.8479 |

## 8. Experimental log

**Finding 1 — the apparent kernel winner depends on an incorrect AUC input.** Using hard decisions gives linear/RBF AUCs 0.8324/0.8342; continuous scores give 0.9105/0.8975. The first pair would reverse the ranking. The hypothesis is that thresholding discards useful rank information. Recomputing both metrics from the same fitted folds confirms the reversal without changing data or models.

**Finding 2 — dropping informative measurements improves a small tree.** Tree R² rises from 0.2921 to 0.3376, while ridge falls from 0.5228 to 0.3861. The hypothesis is that removing ca/thal changes unstable greedy splits and reduces variance. The control reruns the same folds, preprocessing rules, model seed, and depth after removing only those columns. The full-data tree visualization shows their early role, but that alone does not prove why the held-out gain occurs.

**Finding 3 — a deeper tree can reduce MAE while worsening R².** Moving from depth 3 to 4 changes R² 0.2921→0.2842 and MAE 0.7121→0.6939. The hypothesis is that some moderate errors shrink while a smaller set of large errors dominates squared loss. Per-row error decomposition confirms that errors above one grade contribute 84.0% and 82.5% of squared error for the two trees. Their contributions to absolute error are only 61.2% and 60.0%.

**Finding 4 — a useful ranking can give no positive decisions.** AUC-tuned linear SVM has nested AUC 0.9043 but F1 0.5034. Two outer fits choose C=0.0001 and predict zero positives. The hypothesis is that strong regularization and class imbalance leave all scores below zero while retaining their ordering. The saved score maxima are negative in those folds, directly verifying the decision-rule mechanism.

## 9. Limitations and reflection

The main risks are preprocessing leakage, mismatched fold aggregation, hard-label AUC, and using the same results for tuning and performance claims. Independent baseline execution, saved row-level predictions, and the nested check make these issues inspectable. Fixed folds reduce comparison noise but do not remove sampling uncertainty. Numeric category codes, ordinal regression labels, and one small historical clinical cohort further limit generalization. No result establishes clinical usefulness or a causal feature effect. A useful follow-up would evaluate training-only threshold selection and a representation that respects nominal categories, then test on an independent cohort.

Recorded environment: Python 3.13.13, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2. Numerical scans, reference checks, tables, and figures are all regenerated by `main.py`.

### Resources

Chapter 11 covers feature representation, validation, ranking metrics, and generalization. Chapter 12 covers SVM kernels, tree pruning, ridge, and Lasso.

- Supplied `heart_cleveland.csv`, `splits.json`, `README.md`, and `baselines.py`. The baseline script provides reference metrics.
- Janosi, Steinbrunn, Pfisterer, and Detrano (1989), [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease), Cleveland subset.
- scikit-learn documentation for [SVMs](https://scikit-learn.org/stable/modules/svm.html#mathematical-formulation), [tree pruning](https://scikit-learn.org/stable/modules/tree.html#minimal-cost-complexity-pruning), [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html), [Lasso](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html), and [nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).

### AI use statement

The implementation is assisted by Codex with the Codex extension in VSCode. Assistance also covered experiment design, execution, analysis, and preparation of the report and figures.

`reference_check` in `main.py` compares 19 metrics with the supplied baselines. The largest absolute difference is 0.00000329, within the 0.01 tolerance. In `common.py`, `evaluate` passes held-out `decision_function` scores to `classification_metrics`. The baseline AUCs are 0.9105 for linear SVM and 0.8975 for RBF SVM. Hard labels give 0.8324 and 0.8342, respectively, reversing the ranking.
