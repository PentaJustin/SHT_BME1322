"""Reproduce the shared-data comparison and five-seed exploration study."""

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from model_based import ModelBasedAgent
from q_learning import QLearningAgent


STATES = [f'B{i}' for i in range(1, 10)]
GAMMA = 0.9
ALPHA = 0.5
TRAIN_BUDGETS = [500, 1000, 2000]
COLORS = ['#8ab6d6', '#477fa8', '#174a70', '#d67528']


def load_environment(directory):
    path = Path(directory).resolve() / 'glucose_env.py'
    if not path.is_file():
        raise FileNotFoundError(
            f'Place the provided glucose_env.py at {path}, or pass --env-dir.')
    spec = importlib.util.spec_from_file_location('provided_glucose_env', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate_policy(environment, policy, episodes, seed_base):
    """Fresh seeded environments; metrics count post-action observed states."""
    rows = []
    state_visits = dict.fromkeys(STATES, 0)
    initial_states = dict.fromkeys(STATES, 0)
    for episode in range(episodes):
        env = environment.GlucoseEnv(seed=seed_base + episode)
        state = env.reset()
        initial_states[state] += 1
        total, steps, target_steps = 0.0, 0, 0
        done = False
        # reset()==B1 still requires a first action.
        while not done:
            state, reward, done, _ = env.step(policy[state])
            total += reward
            steps += 1
            target_steps += int(state == 'B3')
            state_visits[state] += 1
        rows.append({'episode': episode, 'seed': seed_base + episode,
                     'return': total, 'steps': steps,
                     'target_steps': target_steps,
                     'b1_termination': int(state == 'B1')})
    returns = np.array([r['return'] for r in rows])
    total_steps = sum(r['steps'] for r in rows)
    metrics = {
        'episodes': episodes, 'seed_base': seed_base,
        'mean_return': float(returns.mean()),
        'return_std': float(returns.std(ddof=1)) if episodes > 1 else 0.0,
        'return_se': float(returns.std(ddof=1) / np.sqrt(episodes))
                     if episodes > 1 else 0.0,
        'target_fraction': sum(r['target_steps'] for r in rows) / total_steps,
        'b1_termination_rate': sum(r['b1_termination'] for r in rows) / episodes,
        'mean_steps': total_steps / episodes,
        'post_action_state_visits': state_visits,
        'initial_state_counts': initial_states,
    }
    return metrics, rows


def save_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def model_snapshot(agent, actions):
    return {
        'counts': [[agent.counts[(s, a)] for a in actions] for s in STATES],
        'policy': {s: agent.get_policy(s) for s in STATES},
        'values': {s: agent.get_value(s) for s in STATES},
        'action_values': {
            s: {a: agent.get_reward(s, a) + GAMMA * sum(
                p * agent.get_value(ns)
                for ns, p in agent.get_transition(s, a).items())
                for a in actions} for s in STATES},
        'rewards': {s: {a: agent.get_reward(s, a) for a in actions}
                    for s in STATES},
        'transitions': {s: {a: agent.get_transition(s, a) for a in actions}
                        for s in STATES},
        'iterations': agent.iterations, 'last_sweep_delta': agent.delta,
        'converged': agent.converged,
    }


def moving_average(values, window=50):
    return np.convolve(np.asarray(values, dtype=float),
                       np.ones(window) / window, mode='valid')


def train_online(environment, actions, seed, mode, episodes, eval_count,
                 eval_seed_base):
    agent = QLearningAgent(STATES, actions, gamma=GAMMA, alpha=ALPHA,
                           epsilon=.3, epsilon_decay=.995,
                           epsilon_min=.05, seed=seed)
    rows = []
    # Disjoint from uniform-data and evaluation seeds; paired across schedules.
    environment_seed_base = 2_000_000 + seed * 10_000
    for episode in range(episodes):
        env = environment.GlucoseEnv(seed=environment_seed_base + episode)
        state = env.reset()
        total, steps, targets = 0.0, 0, 0
        epsilon_used = agent.epsilon
        done = False
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total += reward
            steps += 1
            targets += int(state == 'B3')
        rows.append({'episode': episode + 1, 'return': total, 'steps': steps,
                     'target_fraction': targets / steps,
                     'b1_termination': int(state == 'B1'),
                     'epsilon': epsilon_used})
        if mode == 'decay':
            agent.decay_epsilon()
    policy = {s: agent.get_policy(s) for s in STATES}
    evaluation, _ = evaluate_policy(environment, policy, eval_count,
                                    eval_seed_base)
    summary = {
        'seed': seed, 'environment_seed_base': environment_seed_base,
        'episodes': episodes, 'transitions': sum(r['steps'] for r in rows),
        'last_50_mean_return': float(np.mean([r['return'] for r in rows[-50:]])),
        'last_50_b1_rate': float(np.mean([r['b1_termination']
                                        for r in rows[-50:]])),
        'last_50_mean_target_fraction': float(np.mean([
            r['target_fraction'] for r in rows[-50:]])),
        'final_epsilon': agent.epsilon,
        'policy': policy,
        'evaluation': evaluation,
    }
    return rows, summary


def save_figure(fig, path):
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_visits(counts, actions, path):
    counts = np.asarray(counts)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9),
                             gridspec_kw={'width_ratios': [1.05, 1]},
                             layout='constrained')
    im = axes[0].imshow(np.log10(counts + 1), cmap='Blues', aspect='auto')
    axes[0].set(xticks=range(len(actions)), xticklabels=actions,
                yticks=range(len(STATES)), yticklabels=STATES,
                xlabel='Action', ylabel='State', title='Visits for each (state, action)')
    for i in range(len(STATES)):
        for j in range(len(actions)):
            axes[0].text(j, i, str(counts[i, j]), ha='center', va='center',
                         fontsize=9, color='white' if counts[i, j] >= 500 else 'black')
    fig.colorbar(im, ax=axes[0], label='log10(count + 1)', shrink=.85)
    bins = [0, 1, 5, 10, 20, 50, 100, 500, 1000, 5000, 10000, 1e9]
    freq, _ = np.histogram(counts.ravel(), bins=bins)
    labels = ['0', '1-4', '5-9', '10-19', '20-49', '50-99', '100-499',
              '500-999', '1k-4,999', '5k-9,999', '10k+']
    axes[1].bar(range(len(freq)), freq, color=COLORS[2])
    axes[1].set(xticks=range(len(freq)), xticklabels=labels,
                xlabel='Visits per (state, action)', ylabel='Number of pairs',
                title='Distribution across all 36 pairs')
    axes[1].tick_params(axis='x', rotation=55)
    for i, n in enumerate(freq):
        if n:
            axes[1].text(i, n + .12, str(n), ha='center', fontsize=9)
    axes[1].set_ylim(0, max(freq) + 2)
    save_figure(fig, path)


def plot_evaluation(entries, path):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), layout='constrained')
    labels = [name.replace(' ', '\n', 1) for name, _ in entries]
    for ax, key, title in zip(axes, ['mean_return', 'target_fraction',
                                    'b1_termination_rate'],
                             ['Undiscounted episode return', 'Time in B3 (%)',
                              'B1 termination (%)']):
        factor = 1 if key == 'mean_return' else 100
        values = [factor * e[key] for _, e in entries]
        errors = [1.96 * e['return_se'] for _, e in entries] if factor == 1 else None
        ax.bar(range(len(entries)), values, yerr=errors,
               color=COLORS[:len(entries)], capsize=4)
        ax.set(xticks=range(len(entries)), xticklabels=labels, title=title)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        if factor == 100:
            ax.set_ylim(0, 105)
        for i, value in enumerate(values):
            ax.annotate(f'{value:.1f}', (i, value), xytext=(0, 5),
                        textcoords='offset points', ha='center', fontsize=9)
    axes[0].set_ylabel('Mean return (bars: approximate 95% CI)')
    fig.suptitle('Shared uniform data; 500 fresh episodes per policy', fontsize=12)
    save_figure(fig, path)


def plot_online(curves, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    configurations = [('return', 'Training return (50-episode average)', 1),
                      ('target_fraction', 'Mean episode fraction in B3 (%)', 100),
                      ('b1_termination', 'B1 termination (50-episode rate, %)', 100),
                      ('epsilon', 'Exploration probability', 1)]
    for ax, (key, title, factor) in zip(axes.flat, configurations):
        for mode, color, label in [('fixed', COLORS[2], 'Fixed epsilon = 0.3'),
                                    ('decay', COLORS[3], 'Decaying epsilon')]:
            if key == 'epsilon':
                array = np.array([[r[key] for r in rows] for rows in curves[mode]])
                x = np.arange(1, array.shape[1] + 1)
            else:
                array = np.array([moving_average([r[key] for r in rows])
                                  for rows in curves[mode]]) * factor
                x = np.arange(50, array.shape[1] + 50)
            mean, spread = array.mean(axis=0), array.std(axis=0, ddof=1)
            ax.plot(x, mean, label=label, color=color, linewidth=1.5)
            ax.fill_between(x, mean - spread, mean + spread,
                            color=color, alpha=.15, linewidth=0)
        ax.set(xlabel='Training episode', title=title)
        ax.grid(alpha=.2)
    axes[0, 0].legend(frameon=False)
    axes[1, 0].set_ylim(-3, 103)
    axes[1, 1].set_ylim(0, .33)
    fig.suptitle('Five seeds; shaded bands show one sample standard deviation',
                 fontsize=12)
    save_figure(fig, path)


def plot_online_evaluation(online, path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout='constrained')
    for ax, key, label, factor in zip(
            axes, ['mean_return', 'target_fraction', 'b1_termination_rate'],
            ['Greedy mean return', 'Greedy time in B3 (%)', 'Greedy B1 termination (%)'],
            [1, 100, 100]):
        values = [[s['evaluation'][key] * factor for s in online[mode]]
                  for mode in ['fixed', 'decay']]
        for i, seed_values in enumerate(values):
            mean, std = np.mean(seed_values), np.std(seed_values, ddof=1)
            ax.bar(i, mean, color=[COLORS[2], COLORS[3]][i], alpha=.7,
                   yerr=std, capsize=5)
            ax.scatter(np.full(len(seed_values), i) + np.linspace(-.12, .12, len(seed_values)),
                       seed_values, s=20, color='black', zorder=3)
        ax.set(xticks=[0, 1], xticklabels=['Fixed', 'Decay'], title=label)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        if factor == 100:
            ax.set_ylim(0, 105)
    fig.suptitle('Final greedy policies: 500 evaluation episodes per seed; bars show seed SD',
                 fontsize=11)
    save_figure(fig, path)


def write_tables(results, path):
    actions = results['config']['actions']
    full = results['model_based']['2000']
    q = results['q_learning']
    lines = ['| State | Model action | Model value | Q action | ' +
             ' | '.join(f'Q({a})' for a in actions) + ' |',
             '| --- | --- | ---: | --- | ' + ' | '.join(['---:'] * len(actions)) + ' |']
    for s in STATES:
        lines.append(f"| {s} | {full['policy'][s]} | {full['values'][s]:.4f} | "
                     f"{q['policy'][s]} | " +
                     ' | '.join(f"{q['q_values'][s][a]:.4f}" for a in actions) + ' |')
    lines += ['', '| Method | Return | Return SE | B3 time | B1 termination | Mean steps |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name, metrics in results['evaluation'].items():
        lines.append(f"| {name} | {metrics['mean_return']:.4f} | "
                     f"{metrics['return_se']:.4f} | {metrics['target_fraction']:.2%} | "
                     f"{metrics['b1_termination_rate']:.2%} | {metrics['mean_steps']:.2f} |")
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-dir', type=Path,
                        default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parent)
    parser.add_argument('--data-seed', type=int, default=2026)
    parser.add_argument('--eval-seed-base', type=int, default=100000)
    parser.add_argument('--online-episodes', type=int, default=2000)
    args = parser.parse_args()
    if args.online_episodes < 50:
        parser.error('--online-episodes must be at least 50')
    environment = load_environment(args.env_dir)
    actions = list(environment.GlucoseEnv(seed=0).actions)
    figures, outputs = args.output_dir / 'figures', args.output_dir / 'results'
    figures.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False})
    data = environment.collect_random_episodes(n_episodes=2000, seed=args.data_seed)
    results = {'config': {
        'states': STATES, 'actions': actions, 'gamma': GAMMA, 'alpha': ALPHA,
        'data_seed': args.data_seed, 'train_episodes': 2000,
        'train_transitions': sum(map(len, data)),
        'data_sha256': hashlib.sha256(json.dumps(data, separators=(',', ':')).encode()).hexdigest(),
        'evaluation_episodes': 500, 'evaluation_seed_base': args.eval_seed_base,
        'online_episodes': args.online_episodes, 'online_seeds': [11, 22, 33, 44, 55],
        'versions': {'python': platform.python_version(),
                     'numpy': np.__version__, 'matplotlib': matplotlib.__version__}},
        'model_based': {}, 'evaluation': {}, 'online': {},
        'q_learning_prefix': {}}
    for budget in TRAIN_BUDGETS:
        agent = ModelBasedAgent(STATES, actions, gamma=GAMMA)
        agent.learn_model(data[:budget])
        agent.run_value_iteration()
        snapshot = model_snapshot(agent, actions)
        snapshot['training_transitions'] = sum(map(len, data[:budget]))
        results['model_based'][str(budget)] = snapshot
        name = f'Model {budget}'
        metrics, rows = evaluate_policy(environment, snapshot['policy'], 500,
                                        args.eval_seed_base)
        results['evaluation'][name] = metrics
        save_csv(outputs / f'evaluation_model_{budget}.csv', rows)
        print(name, json.dumps(metrics), flush=True)
    q_agent = QLearningAgent(STATES, actions, gamma=GAMMA, alpha=ALPHA)
    q_agent.learn(data)
    q_policy = {s: q_agent.get_policy(s) for s in STATES}
    results['q_learning'] = {
        'policy': q_policy,
        'q_values': {s: {a: q_agent.get_q_value(s, a) for a in actions} for s in STATES}}
    metrics, rows = evaluate_policy(environment, q_policy, 500, args.eval_seed_base)
    results['evaluation']['Q-learning 2000'] = metrics
    save_csv(outputs / 'evaluation_q_learning.csv', rows)
    print('Q-learning 2000', json.dumps(metrics), flush=True)
    full = results['model_based']['2000']
    agreement = [s for s in STATES if s != 'B1' and full['policy'][s] == q_policy[s]]
    results['policy_comparison'] = {
        'agreement_states': agreement, 'nonterminal_agreement': len(agreement) / 8,
        'disagreement_states': [s for s in STATES if s != 'B1' and s not in agreement]}
    # Apply both routes to the same smaller prefixes as an extra sample-budget
    # comparison. The main Q-learning result above always uses all 2,000 episodes.
    for budget in TRAIN_BUDGETS[:-1]:
        prefix_agent = QLearningAgent(STATES, actions, gamma=GAMMA, alpha=ALPHA)
        prefix_agent.learn(data[:budget])
        policy = {s: prefix_agent.get_policy(s) for s in STATES}
        prefix_model = results['model_based'][str(budget)]
        prefix_metrics, prefix_rows = evaluate_policy(
            environment, policy, 500, args.eval_seed_base)
        results['q_learning_prefix'][str(budget)] = {
            'policy': policy,
            'q_values': {s: {a: prefix_agent.get_q_value(s, a) for a in actions}
                         for s in STATES},
            'disagreement_states': [s for s in STATES if s != 'B1'
                                    and prefix_model['policy'][s] != policy[s]],
            'evaluation': prefix_metrics}
        save_csv(outputs / f'evaluation_q_prefix_{budget}.csv', prefix_rows)
    plot_visits(full['counts'], actions, figures / 'visit_counts.png')
    plot_evaluation(list(results['evaluation'].items()), figures / 'evaluation.png')
    curves = {}
    for mode in ['fixed', 'decay']:
        results['online'][mode], curves[mode] = [], []
        for seed in results['config']['online_seeds']:
            rows, summary = train_online(environment, actions, seed, mode,
                                          args.online_episodes, 500,
                                          args.eval_seed_base)
            results['online'][mode].append(summary)
            curves[mode].append(rows)
            save_csv(outputs / f'online_{mode}_{seed}.csv', rows)
            print(f'Online {mode} seed={seed}: ' + json.dumps(summary), flush=True)
    plot_online(curves, figures / 'epsilon_learning.png')
    plot_online_evaluation(results['online'], figures / 'online_greedy_evaluation.png')
    (outputs / 'metrics.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    write_tables(results, outputs / 'tables.md')
    save_csv(outputs / 'visit_counts.csv', [
        {'state': s, **{a: full['counts'][i][j] for j, a in enumerate(actions)}}
        for i, s in enumerate(STATES)])
    print('Results:', outputs.resolve())
    print('Figures:', figures.resolve())


if __name__ == '__main__':
    main()
