"""Verify the committed compact evidence, without images, weights or training."""
from pathlib import Path
import argparse, csv, hashlib, json
import numpy as np
from verify_gym_outputs import Audit, metrics, rate, read_json, read_npz

def rows(p):
    with p.open(newline='', encoding='utf-8') as f: return list(csv.DictReader(f))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--report',type=Path)
    args=parser.parse_args(); paper=args.paper; out=paper/'results'; a=Audit()
    ss=rows(out/'sessions.csv'); ats=rows(out/'attempts.csv'); feedback=rows(out/'feedback_sessions.csv')
    split=read_json(out/'split.json'); complete=read_json(out/'COMPLETE.json')
    T,P,C,V=(np.array(split[k],dtype=np.int64) for k in ['T_indices','P_indices','control_panel_indices','validation_indices'])
    a.same(np.sort(np.r_[T,P]),np.arange(4708),'original training index partition')
    a.check(not set(T)&set(P) and set(C)<=set(P),'fitting/control index separation')
    train_y=None
    for name,n in complete['accepted_sessions'].items():
        model_ss=sorted([r for r in ss if r['model']==name],key=lambda r:int(r['session']))
        a.same([int(r['session']) for r in model_ss],np.arange(n+1),name+' accepted sequence')
        base=model_ss[0]
        for r in model_ss:
            session=int(r['session']); tag=f'{name}_D0' if session==0 else f"{name}_session{session}_attempt{r['accepted_attempt']}"
            d=read_npz(out/'clean_logits'/f'{tag}.npz'); y=d['official_train_labels'].astype(np.int64); train_y=y
            for cohort,ids in [('T',T),('P',P),('original_train',np.arange(4708))]:
                for key,value in metrics(d['official_train_logits'][ids],y[ids]).items(): a.close(value,r[f'{cohort}_{key}'],f'{tag} {cohort} {key}')
            for key,value in metrics(d['validation_logits'],d['validation_labels']).items(): a.close(value,r[f'V_{key}'],f'{tag} V {key}')
            a.check(float(base['T_balanced_accuracy'])-float(r['T_balanced_accuracy'])<=.01+1e-12,f'{tag} fitting guard')
            a.check(float(base['V_balanced_accuracy'])-float(r['V_balanced_accuracy'])<=.02+1e-12,f'{tag} validation guard')
        for r in [r for r in ats if r['model']==name]:
            tag=f"{name}_session{r['session']}_attempt{r['attempt']}"; d=read_npz(out/'clean_logits'/f'{tag}.npz')
            tb=metrics(d['official_train_logits'][T],d['official_train_labels'][T])['balanced_accuracy']
            vb=metrics(d['validation_logits'],d['validation_labels'])['balanced_accuracy']
            a.close(tb,r['T_BA'],tag+' fitting BA'); a.close(vb,r['V_BA'],tag+' V BA')
            passed=float(base['T_balanced_accuracy'])-tb<=.01+1e-12 and float(base['V_balanced_accuracy'])-vb<=.02+1e-12
            a.check(passed==(r['guards_pass']=='True'),tag+' guard decision')
        for kind in ['validation','test']:
            curve_rows=rows(out/f'{kind}_curves.csv'); baseline=None
            for r in model_ss:
                session=int(r['session']); tag=f'{name}_D{session}' if kind=='test' or session==0 else f"{name}_session{session}_attempt{r['accepted_attempt']}"
                d=read_npz(out/f'{kind}_logits'/f'{tag}.npz'); y=d['labels'].astype(np.int64); current=(d['clean_logits']>=0)==y
                if baseline is None: baseline=current.copy()
                a.same(d['current_correct'],current,tag+' current eligibility'); a.same(d['baseline_correct'],baseline,tag+' fixed D0 eligibility')
                last=-(2*y-1)*d['clean_logits']; vmean=[]
                for j,b in enumerate(d['epsilon_255']):
                    cr=next(t for t in curve_rows if t['model']==name and int(t['session'])==session and float(t['epsilon_255'])==b)
                    z=d['attacked_logits'][j]; m=metrics(z,y); wrong=(z>=0)!=y
                    a.close(m['accuracy'],cr['full_accuracy'],f'{tag} {kind} {b} accuracy')
                    a.close(m['balanced_accuracy'],cr['full_balanced_accuracy'],f'{tag} {kind} {b} BA')
                    a.close(rate(wrong,current,y),cr['conditional_balanced_asr'],f'{tag} conditional ASR')
                    a.close(rate(wrong,baseline,y),cr['baseline_correct_balanced_failure_rate'],f'{tag} fixed-baseline failure')
                    margin=-(2*y-1)*z; a.check(np.all(margin>=last-1e-5),f'{tag} retained margin'); last=margin
                    a.check(d['linf_255'][j].max()<=b+2e-5,f'{tag} saved norm array')
                    if b>0:vmean.append(m['balanced_accuracy'])
                if kind=='validation':a.close(np.mean(vmean),r['validation_mean_robust_BA'],tag+' validation mean')
        queries=rows(out/'control_queries.csv')
        for f in [f for f in feedback if f['model']==name]:
            session=int(f['session']); d=read_npz(out/'control_logits'/f'{name}_session{session}.npz'); y=d['labels'].astype(np.int64)
            a.same(y,train_y[C],name+' control labels'); mask=(d['clean_logits']>=0)==y; passing=[]
            for j,b in enumerate(d['budgets_255']):
                q=rate((d['attacked_logits'][j]>=0)!=y,mask,y)
                cr=next(r for r in queries if r['model']==name and int(r['session'])==session and float(r['epsilon_255'])==b)
                a.close(q,cr['final_archive_balanced_asr'],name+' controller score')
                if q>=.8:passing.append(b)
            a.close(min(passing),f['epsilon_255'],name+' weakest passing sampled budget')
        chosen=max(model_ss,key=lambda r:(float(r['validation_mean_robust_BA']),float(r['V_balanced_accuracy']),-int(r['session'])))
        a.check(int(chosen['session'])==read_json(out/f'{name}_selection.json')['selected_session'],name+' validation-only selection')
    provenance=rows(out/'feedback_provenance.csv')
    for r in provenance:
        i=int(r['original_train_index']); y=int(r['true_label'])
        a.check(i in set(T) and y==train_y[i] and int(r['source_clean_prediction'])==y and int(r['attacked_prediction'])!=y,'feedback source-label/flip provenance')
        a.check(float(r['max_linf_255'])<=float(r['epsilon_255'])+2e-5,'recorded feedback norm')
    for name in complete['accepted_sessions']:
        cumulative=0
        for f in sorted([r for r in feedback if r['model']==name],key=lambda r:int(r['session'])):
            selected=[r for r in provenance if r['model']==name and r['session']==f['session']]
            a.check(len(selected)==int(f['new_feedback_count']),'feedback count')
            if f['accepted_feedback']=='True':cumulative+=len(selected)
            a.check(cumulative==int(f['cumulative_coach_examples_after']),'cumulative accepted augmentation')
    ref=out/'refinement'; rr=rows(ref/'per_query_image_results.csv'); qs=rows(ref/'query_metrics.csv')
    a.check(len(rr)==11232 and len(qs)==18,'historical refinement row counts')
    for q in qs:
        r=sorted([r for r in rr if r['model']==q['model'] and r['epsilon_255']==q['epsilon_255']],key=lambda r:int(r['test_index']))
        a.same([int(t['test_index']) for t in r],np.arange(624),'refinement complete test IDs')
        y=np.array([int(t['true_class']) for t in r]); mask=np.array([t['common_clean_correct']=='True' for t in r])
        z=np.array([float(t['final_archive_logit']) for t in r]); a.same(np.bincount(y[mask]),[149,385],'historical fixed common cohort')
        a.close(rate((z>=0)!=y,mask,y),q['final_archive_common_balanced_asr'],'refinement BASR from logits')
    for summary in read_json(ref/'threshold_summary.json'):
        model_q=[q for q in qs if q['model']==summary['model']]
        observed=min(float(q['epsilon_255']) for q in model_q if float(q['final_archive_common_balanced_asr'])>=.8)
        a.close(observed,summary['lowest_observed_passing_epsilon_255'],'historical threshold')
    manifest=paper/'MANIFEST.json'
    if manifest.exists():
        for item in read_json(manifest)['files']:
            a.check(hashlib.sha256((paper/item['path']).read_bytes()).hexdigest()==item['sha256'],'committed file SHA256: '+item['path'])
    report={'status':'passed' if not a.failures else 'failed',**dict(a.counts),'failures':a.failures,
        'scope':'Committed compact evidence only; no downloaded dataset, checkpoint forwards, optimizer replay, or excluded attack-tensor inspection.',
        'omitted_checks':['pixel-hash grouping and normalization from source pixels','actual feedback tensor norms and source pixels','model/checkpoint inference and training reproduction'],
        'historical_full_audit':'results/verification.json records the earlier full-artifact1599-check audit; it is historical provenance, not this compact check.'}
    if args.report: args.report.parent.mkdir(parents=True,exist_ok=True); args.report.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2)); return bool(a.failures)

if __name__=='__main__':raise SystemExit(main())
