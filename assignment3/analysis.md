# Short Answers

WangYihao 2023531015

## 1. Sensitivity to sparse state-action visits

Direct Q-learning shows more policy variation at sparse states in this run.
It disagrees with model-based planning at B9 with 500 episodes and at B8 with
1,000 episodes. The model's greedy policy is unchanged across all three budgets.
A one-pass Q update with constant $\alpha=0.5$ gives recent rewards and
bootstrap targets substantial weight. Model learning averages transitions
and rewards for each pair, then propagates these averages through planning.
An inaccurate sparse row can still affect other states. At the full
2,000-episode budget, both methods agree on all eight nonterminal states.
Their evaluation metrics are also identical. These observations do not
establish that Q-learning is generally more sensitive.

## 2. An observed policy disagreement

The full-data policies agree. A disagreement appears at B9 in the same-data
500-episode comparison. Model-based planning selects `i2`, while Q-learning
selects `i1`. This prefix contains 59 observations of `(B9, i1)` and 46 of
`(B9, i2)`. The model action values are −13.0384 and −8.5091.
The corresponding Q values are −9.9391 and −13.6045.
Finite sampling and different value propagation may explain this difference.
Planning repeatedly uses an averaged transition model. The ordered Q pass
retains large contributions from recent sampled targets. Both select `i2`
after 2,000 episodes. The prefix disagreement does not change the measured
return because these 500 evaluation trajectories never visit B9.
