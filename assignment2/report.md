# Handwritten Digits Classification with Naive Bayes and a Small Bayesian Network

WangYihao 2023531015

## 1. Overall design

This project fits two classifiers on the 60,000 MNIST training images and evaluates them on the 10,000 test images. Each image is $28\times28$ grayscale pixels. `main.py` loads the supplied IDX files, checks their SHA-256 values, and flattens the images to arrays of shape $(n,784)$. Both model files implement `fit(X, y)` and `predict(X)`.

Foreground pixels are defined by `pixel > 128` in both models. Naive Bayes uses the 784 binary pixels. The Bayesian network crops the foreground and calculates twelve discrete shape features. The threshold, feature bins, graph, and smoothing coefficient $\alpha=1$ were fixed before testing. The test labels are used for evaluation and error examples, not for fitting.

## 2. Naive Bayes

Let $b_j\in\{0,1\}$ be binary pixel $j$ and $y\in\{0,\ldots,9\}$ the digit. Given $y$, the model treats the pixels as conditionally independent:

$$
P(y,b)=P(y)\prod_{j=1}^{784}P(b_j\mid y).
$$

In `NaiveBayesClassifier.fit`, $n_y$ counts training images of class $y$, and $s_{yj}$ counts foreground pixels at position $j$ in that class. The class prior and Bernoulli parameter are

$$
\pi_y=\frac{n_y+\alpha}{N+10\alpha},\qquad
\theta_{yj}=\frac{s_{yj}+\alpha}{n_y+2\alpha}.
$$

Laplace smoothing is applied with $\alpha=1$. The denominators contain ten possible classes and two possible pixel states, respectively. By Bayes' rule, $P(y\mid b)$ is proportional to $P(y,b)$ for the same image $b$. The code compares classes with the log score

$$
S_y=\log\pi_y+\sum_{j=1}^{784}
\big[b_j\log\theta_{yj}+(1-b_j)\log(1-\theta_{yj})\big],
\qquad \hat y=\arg\max_y S_y.
$$

The code stores $\log\theta_{yj}-\log(1-\theta_{yj})$ in `_weights` and $\log\pi_y+\sum_j\log(1-\theta_{yj})$ in `_bias`. Thus `_log_joint` calculates all ten scores by a matrix multiplication, and `predict` takes their maximum. The background pixels are included in `_bias`. `predict_proba` exponentiates normalized log scores when probabilities are needed.

## 3. Small Bayesian network

In `extract_features(X)`, each binary image is cropped to its foreground bounding box, and the crop is divided into a $3\times3$ grid without resizing. The twelve features are:

| Feature                            | Measurement                                                  | Four boundaries between states 0–4 |
| ---------------------------------- | ------------------------------------------------------------ | ----------------------------------- |
| TL, TC, TR; ML, MC, MR; BL, BC, BR | Foreground fraction in each grid region                      | 0.10, 0.25, 0.40, 0.60              |
| Aspect                             | Crop width divided by height                                 | 0.35, 0.55, 0.75, 1.00              |
| LR                                 | Fraction of crop pixels equal to their left-right reflection | 0.50, 0.65, 0.75, 0.85              |
| TB                                 | Fraction of crop pixels equal to their top-bottom reflection | 0.50, 0.65, 0.75, 0.85              |

The nine densities record where the ink is; Aspect records the digit's proportions; LR and TB record reflection agreement. Each measurement is assigned a state from 0 to 4 with `np.searchsorted(..., side="right")`. Reflection agreement counts matching background pixels too. A blank image has density and Aspect states 0 and reflection states 4.

The class node $Y$ is set as the root and connected to all twelve observed features. In `FEATURE_PARENTS`, one additional feature parent is specified for eight nodes:

![Bayesian network structure](figures/bayes_net_structure.png)

| Edge                           | Meaning of the conditional dependence                                         |
| ------------------------------ | ----------------------------------------------------------------------------- |
| $Y\to F_i$ for every feature | Each digit has its own pattern of ink, proportions, and reflection agreement. |
| TL $\to$ ML                  | A left stroke or loop can continue from the top into the middle.              |
| TC $\to$ MC                  | A central stroke can continue from the top into the middle.                   |
| TR $\to$ MR                  | A right stroke or loop can continue from the top into the middle.             |
| ML $\to$ BL                  | The left stroke or loop can continue into the bottom.                         |
| MC $\to$ BC                  | A central stroke or tail can continue into the bottom.                        |
| MR $\to$ BR                  | A right stroke or curve can continue into the bottom.                         |
| Aspect $\to$ LR              | A narrow and a wide crop can have different left-right agreement.             |
| Aspect $\to$ TB              | A narrow and a wide crop can have different top-bottom agreement.             |

The graph has no cycles, and each feature has one or two parents. All features are observed; there are no hidden nodes. With $c\in\{L,C,R\}$ and $A=\text{Aspect}$, its joint probability is

$$
P(y,F)=P(y)P(A\mid y)P(LR\mid y,A)P(TB\mid y,A)
\prod_c P(T_c\mid y)P(M_c\mid y,T_c)P(B_c\mid y,M_c).
$$

`BayesNetClassifier.fit` counts each class, parent state, and child state with `np.add.at`. For a five-state child $F_i$ with feature parent $G_i$, the CPT entry is

$$
P(F_i=v\mid Y=y,G_i=p)=
\frac{N(y,p,v)+\alpha}{N(y,p)+5\alpha}.
$$

When $Y$ is the only parent, the denominator is $n_y+5\alpha$. Each CPT sums to one over its child states. An unseen parent configuration gets probability $1/5$ for every child state. `_log_joint` adds the log class prior and the twelve log CPT entries for each candidate digit; `predict` selects the largest score. Compared with Naive Bayes, these eight feature likelihoods also depend on one observed feature parent.

## 4. Results and errors

This project evaluates both models on the full test set with $\alpha=1$. For each digit, precision is $TP/(TP+FP)$, recall is $TP/(TP+FN)$, and F1 is $2PR/(P+R)$. The macro values average the ten digit values equally; a zero denominator gives zero.

| Model            | Accuracy | Macro precision | Macro recall | Macro F1 |
| ---------------- | -------: | --------------: | -----------: | -------: |
| Naive Bayes      |   84.33% |          84.41% |       84.09% |   84.16% |
| Bayesian network |   80.23% |          80.10% |       79.95% |   79.99% |

Naive Bayes correctly classified 8,433 images, and the network classified 8,023. Naive Bayes was higher by 4.10 percentage points. The network had higher recall for digit 4 (84.22% versus 81.47%) but lower recall for digit 8 (63.96% versus 78.34%). These models also use different features, so this comparison does not measure the effect of the graph edges alone.

The confusion matrices below have true digits in rows and predicted digits in columns. `main.py` computes them from the predictions and saves the counts to CSV as well.

![Naive Bayes confusion matrix](figures/naive_bayes_confusion.png)

![Bayesian network confusion matrix](figures/bayes_net_confusion.png)

Counting both directions, the largest confused pairs were 4/9 (202), 3/5 (135), and 3/8 (111) for Naive Bayes; and 5/8 (169), 2/3 (164), and 3/8 (160) for the network. The figures show six misclassified test images per model, chosen from their most frequent one-way confusions. The displayed indices refer to the original MNIST test set.

![Naive Bayes misclassified examples](figures/naive_bayes_errors.png)

![Bayesian network misclassified examples](figures/bayes_net_errors.png)

For example, Naive Bayes predicts 9 for a 4 at test index 65 and 3 for an 8 at index 268. It scores pixels separately, so it does not directly record the open top of the 4 or the two loops of the 8. The network predicts 5 for that same 8 at index 268, 2 for a 3 at index 158, and 9 for a 4 at index 4. Its region averages do not record the exact stroke path or whether a loop is closed. These are plausible explanations for the errors, not a way to identify one definite cause for each image.

## 5. Discussion

The main implementation difficulty was keeping probabilities defined for zero counts and stable across many factors. Both models use Laplace smoothing and add log probabilities. The scores were checked against direct calculations on small data, and every CPT was confirmed to sum to one.

Naive Bayes keeps every pixel position but treats related pixels as independent. A shift in handwriting can change many pixel values, and binary thresholding removes gray levels. The network includes selected dependencies, but its twelve binned features discard detail inside the nine regions. The reflection features also count background agreement. The fixed graph omits other relations, such as links between neighboring columns.

For a further comparison, the same twelve features could be used with and without the eight extra edges. This would show how much the hand-specified dependencies change the predictions. Different discrete shape features could also be evaluated for the missed strokes, while keeping the network's node, state, and parent limits.

### Resources and assistance

The model equations follow the Chapter 5 and Chapter 6 lecture slides. This project uses the provided MNIST image and label files and `mnist_loader.py` to read them. GPT-6 Sol assisted with establishing the basic project structure, arranging the report text, and displaying the result images.
