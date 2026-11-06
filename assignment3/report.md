# Blood Glucose Management with Model Learning and Q-Learning

WangYihao 2023531015

## 1. Overall design

This project compares two tabular learning routes on the supplied nine-state,
four-action simulator. `ModelBasedAgent` estimates transitions and mean rewards
from experience, then plans by value iteration. `QLearningAgent` updates action
values directly from the same experience. Neither agent imports the simulator
or reads its internal quantities. `main.py` collects trajectories with the supplied helper and evaluates them through the public environment interface.
The `info` dictionary is discarded.

The main dataset contains 2,000 uniformly random episodes generated with seed 2026.
These yield **21,825 transitions**, rather than 400,000, because random actions often end episodes early. Both routes receive exactly the same ordered
five-tuples. The model ablation uses the first 500, 1,000, and 2,000 episodes.
The discount is $\gamma=0.9$. Q-learning uses $\alpha=0.5$ and one pass through the data.
There is no shuffling, replay, action sampling, or exploration-rate decay.

All greedy evaluations use 500 new trajectories with environment seeds
100000–100499, paired across policies. An initial B1 state still receives an action. Only `step()` ends an episode. Evaluation stops on the supplied `done`
flag, including the 200-step limit. These metrics are calculated from observed
post-action states:

$$
\overline G=\frac1{500}\sum_e\sum_{t=0}^{T_e-1}r_{e,t},\qquad
f_{B3}=\frac{\sum_{e,t}\mathbf1[s_{e,t+1}=B3]}{\sum_e T_e},\qquad
p_{B1}=\frac{\#\{e:s_{e,T_e}=B1\}}{500}.
$$

The reported return is undiscounted. Discounting is used only for learning and planning. Reset states are excluded from the time fraction and do not count
as B1 entry terminations.

## 2. Part A: learned model and value iteration

### 2.1 Model estimation and coverage

`learn_model` creates transition counts, visit counts, and reward sums using
ordinary dictionaries and loops. For a visited pair,

$$
\widehat P(s'\mid s,a)=\frac{N(s,a,s')}{N(s,a)},\qquad
\widehat R(s,a)=\frac{\sum_{j:(s_j,a_j)=(s,a)}r_j}{N(s,a)}.
$$

The reward is averaged over all visits to $(s,a)$.
Each observed reward already includes the action cost. No reward table is reconstructed from
the simulator. Every transition row contains all nine successor states and
sums to one. For $N(s,a)=0$, the implementation uses a uniform
distribution $1/9$ and reward zero. This avoids division by zero without favoring one successor.
The uniform row is a placeholder for missing data.
It does not establish that the true transitions are uniform. Positive successor values
can make such a row optimistic. All 36 pairs are visited in the three datasets
used here, so this default does not determine their policies.

![Visit counts and their histogram](figures/visit_counts.png)

The full-data counts range from 18 to 1,348. B1 has counts $(28,18,18,29)$ in action order $(w,g,i1,i2)$.
Its outgoing experiences occur only when reset starts there. The two pairs with fewer than 20 visits are
$(B1,g)$ and $(B1,i1)$. B8 has 209–242 visits per action, and B9 has 187–215,
compared with 1,233–1,348 at B3. Thus a uniform action policy still gives
uneven state coverage. The histogram counts pairs, while the heatmap shows
which states account for the sparse pairs.

### 2.2 Synchronous planning and policy

Starting with $V_0(s)=0$, `run_value_iteration` computes

$$
\widehat Q_k(s,a)=\widehat R(s,a)+\gamma
\sum_{s'}\widehat P(s'\mid s,a)V_k(s'),\qquad
V_{k+1}(s)=\max_a\widehat Q_k(s,a).
$$

Every state reads the same previous value dictionary. Scanning stops when
$\max_s|V_{k+1}(s)-V_k(s)|<10^{-4}$ or after 1,000 sweeps. Policy extraction
uses one further Bellman lookahead at the final values. Exact ties select the
first supplied action, here $w,g,i1,i2$. The full model stopped after 82
sweeps with a last-sweep change of $9.01\times10^{-5}$.

The model backup uses transition probabilities and mean rewards without a learned termination kernel.
A transition into B1 therefore includes $\gamma\widehat V(B1)$.
Part B removes continuation when `done=True`. B1 is not clamped to zero because reset can start there and require
an action. These model values describe the aggregate P/R planning problem.
They are not exact episodic values. The distinction also applies to time-limit endings. Both policies are still
evaluated with the simulator's actual termination rule. This target difference
limits causal claims about the learning route alone.

| State | Model policy | $\widehat V(s)$ | Q-learning policy |
| --- | --- | ---: | --- |
| B1 | g | 1.7622 | g |
| B2 | g | 3.9669 | g |
| B3 | w | 4.7680 | w |
| B4 | i1 | 4.3884 | i1 |
| B5 | i2 | 3.7122 | i2 |
| B6 | i2 | 2.2250 | i2 |
| B7 | i2 | 0.0641 | i2 |
| B8 | i2 | −3.6009 | i2 |
| B9 | i2 | −9.9606 | i2 |

At B4, the model selects `i1`. Its estimated immediate reward is 0.2899,
compared with −0.2086 for `i2`. Their estimated probabilities of entering B3 are 0.5646 and 0.5423, respectively.
The probability of entering B2 is 0.3421 for `i2`, versus 0.0101 for `i1`. Including continuation gives action values
4.3884 for `i1` and 3.7912 for `i2`. The larger dose more often moves below the target bin and has a larger action cost.
Thus `i1` has the better estimated tradeoff. These are simulator-specific estimates.

### 2.3 Data-budget ablation

| Training episodes | Transitions | Smallest pair count | Mean transition L1 difference | Mean reward difference | Greedy return | B3 time | B1 termination |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 5,336 | 2 | 0.0866 | 0.1427 | 89.7132 | 63.47% | 0/500 |
| 1,000 | 11,140 | 5 | 0.0578 | 0.0775 | 89.7132 | 63.47% | 0/500 |
| 2,000 | 21,825 | 18 | 0 | 0 | 89.7132 | 63.47% | 0/500 |

Each model is compared with the 2,000-episode estimate.
Differences are averaged equally over the 36 pairs.
They do not measure error against a known true model. The transition statistic sums absolute successor-probability differences within each row.
The reward statistic is an absolute difference. Both decrease from 500 to 1,000 episodes. The policies remain identical at all three budgets.
However, $\widehat V(B4)$ changes from 4.7199 to 4.3783 to 4.3884. More data changes the numerical estimates without
necessarily changing their maximizing actions. These results establish policy
stability on these nested samples, not a general absence of sample-size effects.

## 3. Part B: direct action-value learning

`QLearningAgent` initializes all 36 entries to zero. `learn` visits episodes
and transitions in their original order and calls `update` once per record:

$$
y=r+\gamma(1-\mathbf1[\mathrm{done}])\max_{a'}Q(s',a'),\qquad
Q(s,a)\leftarrow Q(s,a)+\alpha[y-Q(s,a)].
$$

The implementation avoids accessing successor Q values at all when `done` is
true. The maximum uses all available actions, regardless of the dataset's behavior action.
The update is therefore off-policy. The `mode` argument has
no effect on this offline pass. Exploration is implemented separately through
`select_action` and `decay_epsilon` for the online experiments.

| State | $Q(w)$ | $Q(g)$ | $Q(i1)$ | $Q(i2)$ | Greedy action |
| --- | ---: | ---: | ---: | ---: | --- |
| B1 | −1.8027 | 3.0793 | −10.1847 | −10.4000 | g |
| B2 | 2.8473 | 6.3169 | −8.4040 | −10.3294 | g |
| B3 | 7.5134 | 5.1783 | 7.0982 | 1.4429 | w |
| B4 | 5.5966 | 3.8031 | 6.6244 | 6.0288 | i1 |
| B5 | 2.1939 | 1.9172 | 4.7999 | 6.7380 | i2 |
| B6 | 0.5764 | −2.4878 | 2.8065 | 3.0991 | i2 |
| B7 | −10.1200 | −3.9934 | −4.8231 | 0.1379 | i2 |
| B8 | −5.9833 | −18.6900 | −4.6662 | −3.2986 | i2 |
| B9 | −10.4911 | −18.2300 | −13.6045 | −8.2173 | i2 |

The final policies agree on **8/8 nonterminal states (100%)**.
They also agree after a B1 reset. Their numerical values differ: for example,
the largest Q entry at B3 is 7.5134 versus model value 4.7680. Value iteration plans the empirical model to a fixed point.
The one-pass Q table instead uses changing bootstrap targets and a constant learning rate. Recent observations therefore
retain substantial influence. The different terminal targets described above
also prevent equating the two value tables.

## 4. Greedy evaluation and smaller-budget disagreements

![Evaluation and model data-budget comparison](figures/evaluation.png)

Every policy in the main figure obtains mean undiscounted return **89.7132**,
B3 time **63.473%**, and **zero B1 entry terminations in 500 episodes**.
The episode-return standard deviation is 16.9247 and its standard error is 0.7569.
The return bars show approximate 95% intervals using $1.96\,\mathrm{SE}$. All episodes last 200 steps, so the target-time count is
63,473 out of 100,000 transitions. There are 24 initial B1 resets, and each
receives an action. Zero observed B1 terminations does not establish zero
termination probability.

The paired returns are identical because the policies are identical.
This does not establish equal estimation error or a general performance advantage. To inspect value propagation at smaller
budgets, the Q agent was also trained on the same 500- and 1,000-episode
prefixes used for the model ablation:

| Shared episodes | Nonterminal agreement | Disagreement | Model action | Q action | Relevant model action values | Relevant learned Q values |
| ---: | ---: | --- | --- | --- | --- | --- |
| 500 | 7/8 | B9 | i2 | i1 | i1: −13.0384; i2: −8.5091 | i1: −9.9391; i2: −13.6045 |
| 1,000 | 7/8 | B8 | i2 | i1 | i1: −5.7527; i2: −3.5563 | i1: −2.2939; i2: −3.7012 |
| 2,000 | 8/8 | None | — | — | — | — |

At the 500-episode B9 disagreement, the four action counts are
$(50,49,59,46)$. Planning repeatedly propagates values through a model that
averages those observations. Q-learning updates only sampled entries, with
half of the previous estimate replaced by each latest target. Finite coverage,
sample order, and different propagation paths can therefore reverse the
ranking. This is a possible mechanism, not an isolated causal measurement.

Both extra Q policies also obtain the same three evaluation metrics. The evaluation trajectories visit B7 only 35 times and never visit B8 or B9.
None starts in those two bins. Consequently, these policy disagreements are
invisible to the specified reset-distribution evaluation. Checking per-state
policies supplies information that the average return alone misses.

## 5. Additional online exploration experiment

Both schedules start from a fresh zero Q table for each of seeds
11, 22, 33, 44, and 55. Each run contains 2,000 online episodes with
$\alpha=0.5$. The fixed schedule uses $\epsilon=0.3$ throughout. The decaying
schedule uses

$$
\epsilon_e=\max(0.05,\;0.3\times0.995^{e-1}),\qquad e=1,2,\ldots,
$$

and first uses the floor in episode 359. Exploration chooses uniformly from
all four actions, including the current greedy action. Environment seeds are
$2{,}000{,}000+10{,}000\times\mathrm{seed}+(e-1)$, paired between schedules
and separate from the offline/evaluation seeds. Each action is followed by one ordinary Q update.
Decay occurs once after an episode.

![Five-seed online learning curves](figures/epsilon_learning.png)

Each curve uses a trailing 50-episode average for each seed.
The mean and one sample standard deviation are then calculated across five seeds.
The target-time curve averages each episode's fraction, so its aggregation
differs from the pooled transition fraction used in greedy evaluation.

| Schedule | Last-50 training return | Last-50 mean B3 fraction | Last-50 B1 termination | Training transitions per seed |
| --- | ---: | ---: | ---: | ---: |
| Fixed | −12.67 ± 2.37 | 43.66% ± 4.66 pp | 98.40% ± 2.19 pp | 74,937 ± 2,026 |
| Decay | 34.81 ± 4.26 | 58.36% ± 1.18 pp | 58.00% ± 5.66 pp | 253,660 ± 2,111 |

Here ± denotes sample standard deviation across seeds, not a confidence
interval. Fixed exploration keeps selecting costly or destabilizing actions
even when a useful greedy action is available. Decay reduces this exploration cost.
Episodes last longer, with a larger proportion of time near the target. The persistent B1 termination rate shows that the positive
epsilon floor still exposes the exploratory behavior to substantial risk.

This illustrates Chapter 9's cost of exploration: actions taken to learn can
reduce rewards collected during training. It is not a numerical regret
estimate because an optimal reference policy's expected reward was not
computed. Equal episode budgets do not imply equal transition budgets.
The decay runs collect about 3.38 times as many transitions because they survive longer. Their training curves therefore compare behavior and
exploration cost, rather than controlling the number of interactions.

For a separate check, the final policies were evaluated greedily, without
exploration, on 500 trajectories per seed:

| Online training schedule | Greedy mean return | Greedy B3 time | Greedy B1 termination |
| --- | ---: | ---: | ---: |
| Fixed | 53.48 ± 52.71 | 61.19% ± 7.26 pp | 9.72% ± 19.66 pp |
| Decay | 60.88 ± 55.49 | 61.56% ± 9.01 pp | 9.40% ± 20.80 pp |

![Final online-trained policies evaluated greedily](figures/online_greedy_evaluation.png)

Each dot is one seed's 500-episode metric.
Bars and error bars summarize the five seeds. One run in each schedule has much lower return than the others.
Final greedy-policy differences are small relative to this spread.
These five runs do not establish a reliable final-policy advantage for decay.
The strong training-return difference should not be confused with that
weaker final-policy comparison.

## 6. Convergence conditions and discussion

The Chapter 9 conditions have the following roles:

1. **Sufficient visits.** Every pair has positive coverage in the main dataset.
   However, 18 visits is sparse and cannot establish the infinite-visit condition.
   A positive exploration floor gives each action a positive probability conditional on reaching a state.
   This alone does not prove infinite visits to every state.
2. **Learning rates.** The usual stochastic-approximation conditions require
   $\sum_t\alpha_t(s,a)=\infty$ and
   $\sum_t\alpha_t(s,a)^2<\infty$. Constant $\alpha=0.5$ fails the second
   condition and can keep responding to noise. One ordered finite pass is
   therefore not a proof of convergence to $Q^*$.
3. **Discount and bounded reward.** Here $\gamma=0.9<1$ and the specified
   rewards lie in $[-10.5,1]$. These bound discounted returns. For a fixed finite empirical P/R model, the Bellman operator is a contraction.
   This explains value iteration's stable convergence. Statistical correctness of
   that model remains a separate issue.

The main implementation difficulty was separating the offline protocol,
online behavior, terminal updates, and undiscounted evaluation. Hand calculations checked count normalization, reward means, and an unvisited row.
Further checks covered synchronous sweeps, a closed-form value problem, ordered Q updates, terminal masking, and action-order ties.

Model learning is useful for small state spaces, where planning sweeps are cheap and transitions can be reused. Errors in
sparse transition rows can also be propagated throughout the model. Direct Q-learning avoids estimating a complete successor distribution.
Its sampled targets and constant learning rate can still produce noisy, order-sensitive estimates. The sparse-prefix disagreements and online seed spread show why
neither route is uniformly more reliable in this experiment.

The simulator aggregates continuous glucose into bins.
Within-bin glucose and unobserved interaction history can change successor distributions.
Treating only the bin as a Markov state is therefore an approximation.
Furthermore, the P/R-only Part A target omits episode termination while the
Q target includes it. A follow-up comparison could learn a continuation
kernel $\widehat C(s,a,s')=N(s,a,s',\mathrm{not\ done})/N(s,a)$ and use
$\widehat R+\gamma\sum_{s'}\widehat C V$ for episodic planning. This would
retain an actionable initial B1 state without bootstrapping through an
episode-ending entry to B1. It is a proposed extension, not the implemented
Part A protocol. Further experiments could vary training seeds and use visit-dependent Q learning rates.
A larger observed state space may require function approximation.
The state representation should be checked first.

### Resources

Chapter 8 covers values, Bellman equations, value iteration, and policy
extraction. Chapter 9 covers model learning, Q-learning, convergence, and
exploration. Experiments use the supplied `glucose_env.py`.
The supplied `sanity_check.py` checks interface compatibility.

### Assistance

GPT-6.1 Sol Ext. High assisted in code framework initialization, report formatting, and result checking.
