"""Plot measured final archive scores; no interpolation or threshold fitting."""
import argparse, csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

paper = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data', type=Path, default=paper/'results/refinement')
parser.add_argument('--coarse', type=Path, default=paper/'results/refinement/original_pareto_fronts.csv')
parser.add_argument('--out', type=Path, default=paper/'paper/figures')
args = parser.parse_args(); data, out = args.data, args.out
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'svg.fonttype': 'none'})
fig, axes = plt.subplots(1, 2, figsize=(6.1, 3.1), sharey=True, constrained_layout=True)
for ax, name, title, color, marker in zip(
        axes, ['compact_cnn', 'resnet18'], ['Compact CNN', 'ResNet-18'],
        ['#14768b', '#cb513b'], ['o', 's']):
    rows = list(csv.DictReader((data / f'{name}_queries.csv').open(newline='')))
    summary = json.loads((data / f'{name}_summary.json').read_text())
    rows = sorted([r for r in rows if float(r['epsilon_255']) >= 1],
                  key=lambda r: float(r['epsilon_255']))
    x = [float(r['epsilon_255']) for r in rows]
    y = [100 * float(r['final_archive_common_balanced_asr']) for r in rows]
    lo = summary['nearest_observed_nonpassing_epsilon_255']
    hi = summary['lowest_observed_passing_epsilon_255']
    passed = 100 * summary['passing_common_balanced_asr']
    failed = 100 * summary['nonpassing_common_balanced_asr']
    ax.axhline(80, color='#697887', linestyle='--', linewidth=1, zorder=1)
    ax.axvspan(lo, hi, color=color, alpha=.12, zorder=0)
    ax.scatter(x, y, color=color, marker=marker, s=27, zorder=3)
    ax.scatter([hi], [passed], facecolors='none', edgecolors=color,
               marker='o', s=120, linewidths=1.2, zorder=4)
    ax.annotate(f'{hi:g}/255\n{passed:.2f}%', xy=(hi, passed),
                xytext=(1.05, 95), ha='left', va='top', color=color,
                arrowprops={'arrowstyle':'-', 'color': color, 'lw': .9},
                bbox={'facecolor':'white', 'edgecolor':'none', 'alpha': .9, 'pad': 2})
    ax.set(title=title, xlabel=r'Budget $255\epsilon$', xlim=(.98, 2.04), ylim=(25, 102))
    ax.set_xticks([1, 1.25, 1.5, 1.75, 2])
    ax.grid(axis='y', color='#e4e8eb', linewidth=.6)
axes[0].set_ylabel('Balanced attack success (%)')
fig.savefig(out / 'refined_attack_thresholds.png', dpi=300)
fig.savefig(out / 'refined_attack_thresholds.svg')
print('Saved refined attack threshold figure from final archive CSVs.')

# Compact publication version of the earlier coarse-budget illustration.
coarse = list(csv.DictReader(args.coarse.open(newline='')))
fig, ax = plt.subplots(figsize=(6.1, 3.6), constrained_layout=True)
ax.axhline(80, color='#697887', linestyle='--', linewidth=1, zorder=1)
ax.axvspan(1, 2, color='#dfe5ed', alpha=.6, zorder=0)
for name, label, color, marker, annotation_y in [
        ('compact_cnn', 'Compact CNN', '#14768b', 'o', 91),
        ('resnet18', 'ResNet-18', '#cb513b', 's', 63)]:
    rows = [r for r in coarse if r['model'] == name]
    ax.scatter([float(r['epsilon_255']) for r in rows],
               [100*float(r['common_balanced_asr']) for r in rows],
               s=70 if name == 'compact_cnn' else 26, marker=marker,
               facecolors='white' if name == 'compact_cnn' else color,
               edgecolors=color, linewidths=1.2, label=label, zorder=3)
    passed = next(100*float(r['common_balanced_asr']) for r in rows
                  if float(r['epsilon_255']) == 2)
    ax.scatter([2], [passed], facecolors='none', edgecolors=color, s=140, zorder=4)
    ax.annotate(f'{passed:.2f}% at 2/255', (2, passed), (3, annotation_y),
                color=color, arrowprops={'arrowstyle':'-', 'color':color, 'lw':1})
ax.scatter([8], [100], marker='x', color='#334453', s=80, zorder=5)
ax.text(4.6, 104, '8/255 dominated by 4/255', fontsize=9, color='#334453')
ax.text(7.9, 81.5, '80% target', ha='right', fontsize=9, color='#596575')
ax.set(xlabel=r'Budget $255\epsilon$ (raw pixels)', ylabel='Balanced attack success (%)',
       xlim=(-.15,8.3), ylim=(-3,112))
ax.set_xticks([0,.5,1,2,4,8], ['0','.5','1','2','4','8'])
ax.set_yticks([0,20,40,60,80,100])
ax.grid(axis='y', color='#e4e8eb', linewidth=.6)
ax.legend(loc='lower right', frameon=False, fontsize=9)
fig.savefig(out / 'just_strong_enough_budget.png', dpi=300)
fig.savefig(out / 'just_strong_enough_budget.svg')
print('Saved compact coarse-budget publication figure.')
