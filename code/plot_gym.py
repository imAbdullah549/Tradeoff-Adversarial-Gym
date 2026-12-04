"""Create Gym session plots from recorded CSVs, without interpolated results.

Primary progress uses fixed-cohort balanced accuracy and the same four reporting
budgets on validation and test. Conditional ASR is shown as a secondary curve.
"""
from pathlib import Path
import argparse, csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PAPER = Path(__file__).resolve().parents[1]
STUDY = PAPER / 'results'
REPORT = PAPER / 'figures' / 'pilot'
GRID = [.5, 1., 2., 4.]
MODELS = [('compact_cnn', 'Compact CNN'), ('resnet18', 'ResNet-18')]

def read(name):
    with (STUDY / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def f(row, name):
    return float(row[name])

def write(name, rows):
    with (REPORT / name).open('w', newline='', encoding='utf-8') as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader(); w.writerows(rows)

def save(fig, name):
    fig.savefig(REPORT / f'{name}.png', dpi=300)
    fig.savefig(REPORT / f'{name}.svg')
    plt.close(fig)

def main():
    global STUDY, REPORT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=STUDY)
    parser.add_argument('--out', type=Path, default=REPORT)
    args = parser.parse_args(); STUDY, REPORT = args.study, args.out
    REPORT.mkdir(parents=True, exist_ok=True)
    assert (STUDY / 'COMPLETE.json').is_file(), 'Wait for the completed frozen-protocol test run.'
    sessions, tests, attempts = read('sessions.csv'), read('test_curves.csv'), read('attempts.csv')
    feedback = read('feedback_sessions.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'svg.fonttype':'none'})
    summary = []
    for model, _ in MODELS:
        model_rows = sorted([r for r in sessions if r['model']==model], key=lambda r:int(r['session']))
        base = model_rows[0]
        base_test = [r for r in tests if r['model']==model and int(r['session'])==0]
        base_test_r = np.mean([f(r,'full_balanced_accuracy') for r in base_test if f(r,'epsilon_255') in GRID])
        for row in model_rows:
            n = int(row['session'])
            curve = [r for r in tests if r['model']==model and int(r['session'])==n]
            assert len(curve)==6
            fixed = [f(r,'full_balanced_accuracy') for r in curve if f(r,'epsilon_255') in GRID]
            assert len(fixed)==4
            test_clean = next(f(r,'full_balanced_accuracy') for r in curve if f(r,'epsilon_255')==0)
            test_r = float(np.mean(fixed))
            coach = next((r for r in feedback if r['model']==model and int(r['session'])==n), None)
            summary.append({'model':model, 'session':n,
                'T_clean_BA_percent':100*f(row,'T_balanced_accuracy'),
                'T_clean_accuracy_percent':100*f(row,'T_accuracy'),
                'T_BA_drop_pp':100*(f(base,'T_balanced_accuracy')-f(row,'T_balanced_accuracy')),
                'original_train_clean_BA_percent':100*f(row,'original_train_balanced_accuracy'),
                'V_clean_BA_percent':100*f(row,'V_balanced_accuracy'),
                'V_BA_drop_pp':100*(f(base,'V_balanced_accuracy')-f(row,'V_balanced_accuracy')),
                'test_clean_BA_percent':100*test_clean,
                'V_mean_robust_BA_percent':100*f(row,'validation_mean_robust_BA'),
                'V_robust_gain_pp':100*(f(row,'validation_mean_robust_BA')-f(base,'validation_mean_robust_BA')),
                'test_mean_robust_BA_percent':100*test_r,
                'test_robust_gain_pp':100*(test_r-base_test_r),
                'selected_control_epsilon_255':f(row,'selected_control_epsilon_255'),
                'accepted_attempt':int(row['accepted_attempt']),
                'new_coach_examples':int(coach['new_feedback_count']) if coach else 0,
                'cumulative_coach_examples':int(coach['cumulative_coach_examples_after']) if coach else 0,
                'augmented_training_examples':int(coach['augmented_training_examples_after']) if coach else 3769})
    write('analysis_summary.csv', summary)
    colors = ['#222b35','#2b8cbe','#087f5b','#c87b22','#9c4380','#563c91']

    fig, axes = plt.subplots(2,2,figsize=(6.1,5.2),sharex='col',sharey='row',constrained_layout=True)
    for col,(model,title) in enumerate(MODELS):
        top, bottom = axes[:,col]
        for sr in [r for r in summary if r['model']==model]:
            n=sr['session']; rows=sorted([r for r in tests if r['model']==model and int(r['session'])==n], key=lambda r:f(r,'epsilon_255'))
            style=dict(marker='o',markersize=3.1,color=colors[n],linestyle='--' if n==0 else '-',
                       linewidth=1.2 if n in [0,5] else .9,label=f'Session {n}')
            top.plot([f(r,'epsilon_255') for r in rows], [100*f(r,'conditional_balanced_asr') for r in rows],**style)
            bottom.plot([f(r,'epsilon_255') for r in rows], [100*f(r,'full_balanced_accuracy') for r in rows],**style)
        top.set(title=title,ylim=(-2,103));top.axhline(80,color='#888888',linestyle=':',linewidth=.8)
        top.grid(alpha=.2);top.legend(fontsize=7.5,frameon=False,loc='lower right')
        bottom.set(xlabel=r'Budget $255\epsilon$',ylim=(-2,103),xticks=[0,1,2,4,8]);bottom.grid(alpha=.2)
        if max(r['session'] for r in summary if r['model']==model)==0:
            top.text(.97,.17,'No accepted update',transform=top.transAxes,ha='right',fontsize=8,color='#8a4038')
    axes[0,0].set_ylabel('Balanced attack success (%)')
    axes[1,0].set_ylabel('Robust test BA (%)')
    save(fig,'gym_attack_curves')

    fig, axes = plt.subplots(2,2,figsize=(6.1,5.0),sharex='col',constrained_layout=True)
    for col,(model,title) in enumerate(MODELS):
        rows=[r for r in summary if r['model']==model]; s=[r['session'] for r in rows]
        top,bot=axes[:,col]
        top.plot(s,[r['T_clean_BA_percent'] for r in rows],'o-',color='#1a6f86',label='Original fitting data')
        top.plot(s,[r['V_clean_BA_percent'] for r in rows],'s-',color='#9a5e25',label='Validation')
        top.plot(s,[r['test_clean_BA_percent'] for r in rows],'^-',color='#805a99',label='Test')
        top.axhline(rows[0]['T_clean_BA_percent']-1,color='#1a6f86',linestyle=':',linewidth=.9)
        top.axhline(rows[0]['V_clean_BA_percent']-2,color='#9a5e25',linestyle=':',linewidth=.9)
        top.set_title(title);top.grid(alpha=.2);top.legend(fontsize=7.2,frameon=False)
        bot.plot(s,[r['V_mean_robust_BA_percent'] for r in rows],'s-',color='#9a5e25',label='Validation')
        bot.plot(s,[r['test_mean_robust_BA_percent'] for r in rows],'^-',color='#805a99',label='Test')
        max_session=max(r['session'] for r in summary)
        bot.set(xlabel='Accepted Gym session',xticks=list(range(max_session+1)),xlim=(-.15,max_session+.15));bot.grid(alpha=.2);bot.legend(fontsize=8,frameon=False)
        if max(s)==0:
            top.text(.5,.18,'No accepted update',transform=top.transAxes,ha='center',fontsize=8,color='#8a4038')
            bot.text(.5,.75,'Stopped at session 1',transform=bot.transAxes,ha='center',fontsize=8,color='#8a4038')
    axes[0,0].set_ylabel('Clean balanced accuracy (%)')
    axes[1,0].set_ylabel('Mean robust BA (%)')
    save(fig,'gym_learning_trajectories')

    fig, axes = plt.subplots(1,2,figsize=(6.1,3.4),constrained_layout=True)
    for ax,(model,title) in zip(axes,MODELS):
        rows=[r for r in summary if r['model']==model]
        ax.axvline(1,color='#b24b3b',linestyle='--',linewidth=1)
        ax.axvline(0,color='#c9cfd4',linewidth=.6);ax.axhline(0,color='#c9cfd4',linewidth=.6)
        xs=[r['T_BA_drop_pp'] for r in rows];ys=[r['test_robust_gain_pp'] for r in rows]
        ax.plot(xs,ys,'o-',color='#216d83',linewidth=1)
        for r in rows:
            ax.annotate(str(r['session']),(r['T_BA_drop_pp'],r['test_robust_gain_pp']),
                        xytext=(4,5),textcoords='offset points',fontsize=8)
        ax.set_title(title); ax.grid(alpha=.15)
        ax.set_xlabel('Original fitting BA drop (pp)')
        xl=ax.get_xlim();ax.set_xlim(min(xl[0],-.12),max(xl[1],1.2))
        if len(rows)==1:
            ax.set_ylim(-1,5)
            ax.text(.5,.7,'No accepted update',transform=ax.transAxes,ha='center',fontsize=8,color='#8a4038')
    axes[0].set_ylabel('Mean test robust BA gain (pp)')
    save(fig,'gym_robustness_preservation')

    # Rejected updates are shown against the validation score actually available
    # for them. They are never selected by a test-set score.
    fig, axes = plt.subplots(1,2,figsize=(6.1,3.45),constrained_layout=True)
    for ax,(model,title) in zip(axes,MODELS):
        base = next(r for r in summary if r['model']==model and r['session']==0)
        ax.axvline(1,color='#b24b3b',linestyle='--',linewidth=1)
        ax.axvline(0,color='#c9cfd4',linewidth=.6);ax.axhline(0,color='#c9cfd4',linewidth=.6)
        accepted = [r for r in summary if r['model']==model]
        ax.plot([r['T_BA_drop_pp'] for r in accepted], [r['V_robust_gain_pp'] for r in accepted],
                'o-',color='#216d83',linewidth=1)
        for r in [r for r in attempts if r['model']==model]:
            x=100*f(r,'T_BA_drop_vs_baseline')
            y=100*f(r,'validation_mean_robust_BA')-base['V_mean_robust_BA_percent']
            passed=r['guards_pass'].lower()=='true'
            if not passed:ax.scatter([x],[y],marker='x',color='#b24b3b',s=40,zorder=5)
            offset = (-17,-12) if model=='compact_cnn' and r['session']=='3' and r['attempt']=='2' else (4,4)
            ax.annotate(f"{r['session']}.{r['attempt']}",(x,y),xytext=offset,textcoords='offset points',fontsize=7.5)
        ax.margins(x=.12,y=.10)
        ax.set(title=title,xlabel='Original fitting BA drop (pp)'); ax.grid(alpha=.15)
    axes[0].set_ylabel('Mean validation robust BA gain (pp)')
    axes[1].legend(handles=[Line2D([0],[0],marker='o',color='#216d83',label='Accepted'),
                           Line2D([0],[0],marker='x',linestyle='none',color='#b24b3b',label='Rejected')],
                   loc='best',fontsize=8,frameon=False)
    save(fig,'gym_guard_decisions')

    table=[r'\begin{table}[t]',r'\centering\small',
           r'\caption{Accepted Gym sessions, with all accuracies in percent. Coach is the cumulative number of correctly labelled adversarial examples added to the 3,769 original fitting images. Robust scores average the four budgets $\{0.5,1,2,4\}/255$ on fixed full cohorts. Session 0 is the baseline; test scores do not determine acceptance or model selection.}',
           r'\label{tab:gym-sessions}',r'\setlength{\tabcolsep}{3pt}',
           r'\begin{tabular}{lrrrrrr}',r'\toprule',
           r'Defender & Session & Coach & \shortstack{Fitting\\accuracy} & \shortstack{Fitting\\BA} & \shortstack{Validation\\robust BA} & \shortstack{Test\\robust BA}\\',
           r'\midrule']
    for model,title in MODELS:
        for r in [v for v in summary if v['model']==model]:
            label='CNN' if model=='compact_cnn' else 'ResNet-18'
            table.append(f"{label} & {r['session']} & {r['cumulative_coach_examples']} & "
                         f"{r['T_clean_accuracy_percent']:.2f} & {r['T_clean_BA_percent']:.2f} & "
                         f"{r['V_mean_robust_BA_percent']:.2f} & {r['test_mean_robust_BA_percent']:.2f} "+r'\\')
        if model=='compact_cnn':table.append(r'\midrule')
    table.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
    (REPORT/'gym_session_table.tex').write_text('\n'.join(table)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
