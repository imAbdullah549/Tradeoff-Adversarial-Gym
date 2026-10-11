"""CPU-only reconciliation of the completed Gym pilot's saved evidence."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
from sklearn.metrics import accuracy_score,balanced_accuracy_score,roc_auc_score

def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def close(a,b):assert abs(float(a)-float(b))<1e-10,(a,b)
def bacc(z,y):return float(balanced_accuracy_score(y,z>=0))

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--gym-script",type=Path,default=Path(__file__).resolve().parent/'run_gym.py');a=ap.parse_args()
    out=a.out;complete=json.loads((out/"COMPLETE.json").read_text());assert complete["status"]=="complete"
    data=np.load(a.data);train=data['train_images'];y=data['train_labels'].reshape(-1).astype(np.int64)
    valy=data['val_labels'].reshape(-1).astype(np.int64);testy=data['test_labels'].reshape(-1).astype(np.int64)
    split=json.loads((out/'split.json').read_text());T=np.array(split['T_indices']);P=np.array(split['P_indices']);C=np.array(split['control_panel_indices']);V=np.array(split['validation_indices'])
    assert sorted(np.concatenate([T,P]).tolist())==list(range(4708)) and not set(T)&set(P)
    hashes=[hashlib.sha256(x.tobytes()).hexdigest() for x in train]
    assert not {hashes[i] for i in T}&{hashes[i] for i in P}
    assert set(C).issubset(set(P)) and np.bincount(y[C]).tolist()==[128,128]
    allhash=set(hashes)
    assert all(hashlib.sha256(data['val_images'][i].tobytes()).hexdigest() not in allhash for i in V) and len(V)==516
    px=train[T].astype(np.float64)/255
    close(px.mean(),split['norm_fit_on_T_only']['mean']);close(px.std(),split['norm_fit_on_T_only']['std']);del px
    protocol=json.loads((out/'protocol.json').read_text())
    assert hashlib.sha256(a.gym_script.read_bytes()).hexdigest()==protocol['input_hashes']['gym_script_sha256']
    sessions=rows(out/'sessions.csv');attempts=rows(out/'attempts.csv');feedback=rows(out/'feedback_sessions.csv')
    validation=rows(out/'validation_curves.csv');tests=rows(out/'test_curves.csv');ctrl=rows(out/'control_queries.csv')
    feedback_count=0;accepted_feedback=0;clean_evaluations=0;curve_rows=0;control_queries=0
    for name,n in complete['accepted_sessions'].items():
        ss=sorted([r for r in sessions if r['model']==name],key=lambda r:int(r['session']))
        assert [int(r['session']) for r in ss]==list(range(n+1))
        baseline=ss[0];history_sources=[];history_labels=[];history_sessions=[]
        for r in ss:
            session=int(r['session']);attempt=int(r['accepted_attempt'])
            tag=f'{name}_D0' if session==0 else f'{name}_session{session}_attempt{attempt}'
            d=np.load(out/'clean_logits'/f'{tag}.npz');tz=d['official_train_logits'];vz=d['validation_logits']
            assert np.array_equal(d['official_train_labels'],y) and np.array_equal(d['validation_labels'],valy[V])
            for label,ids in [('T',T),('P',P),('original_train',np.arange(4708))]:
                close(accuracy_score(y[ids],tz[ids]>=0),r[f'{label}_accuracy']);close(bacc(tz[ids],y[ids]),r[f'{label}_balanced_accuracy']);close(roc_auc_score(y[ids],tz[ids]),r[f'{label}_auroc'])
            close(bacc(vz,valy[V]),r['V_balanced_accuracy']);close(accuracy_score(valy[V],vz>=0),r['V_accuracy'])
            assert float(baseline['T_balanced_accuracy'])-float(r['T_balanced_accuracy'])<=.01+1e-12
            assert float(baseline['V_balanced_accuracy'])-float(r['V_balanced_accuracy'])<=.02+1e-12
            assert (out/'checkpoints'/f'{name}_D{session}.pt').exists();clean_evaluations+=1
        for r in [r for r in attempts if r['model']==name]:
            d=np.load(out/'clean_logits'/f"{name}_session{r['session']}_attempt{r['attempt']}.npz")
            tb=bacc(d['official_train_logits'][T],y[T]);vb=bacc(d['validation_logits'],valy[V])
            close(tb,r['T_BA']);close(vb,r['V_BA']);td=float(baseline['T_balanced_accuracy'])-tb;vd=float(baseline['V_balanced_accuracy'])-vb
            close(td,r['T_BA_drop_vs_baseline']);close(vd,r['V_BA_drop_vs_baseline'])
            assert (r['guards_pass']=='True')==(td<=.01+1e-12 and vd<=.02+1e-12)
            assert int(r['steps']) in [20,40] and int(r['training_examples'])==64*int(r['steps'])
        for r in sorted([r for r in feedback if r['model']==name],key=lambda r:int(r['session'])):
            session=int(r['session']);d=np.load(out/'feedback'/f'{name}_session{session}.npz')
            src=d['official_train_indices'];labels=d['labels'];pool=d['pool_indices'];pooly=d['pool_labels']
            assert len(pool)==512 and np.bincount(pooly).tolist()==[256,256] and set(pool).issubset(set(T))
            assert np.array_equal(pooly,y[pool]) and np.array_equal(labels,y[src])
            clean_correct=(d['pool_clean_logits']>=0)==pooly;flipped=(d['pool_attacked_logits']>=0)!=pooly
            assert clean_correct.all() and np.array_equal(d['pool_success'],clean_correct&flipped)
            assert np.array_equal(src,pool[d['pool_success']])
            assert np.array_equal(d['original_clean_uint8'],train[src,None])
            assert np.array_equal(d['clean_predictions'],labels) and np.all(d['attacked_predictions']!=labels)
            assert np.array_equal(d['feedback_session'],np.full(len(src),session))
            norm=np.max(np.abs(d['attacked']-train[src,None].astype(np.float32)/255),axis=(1,2,3)).astype(np.float64)*255
            assert norm.max()<=float(d['epsilon_255'])+2e-5 and d['attacked'].min()>=0 and d['attacked'].max()<=1
            assert len(src)==int(r['new_feedback_count']);feedback_count+=len(src)
            if r['accepted_feedback']=='True':
                assert session<=n
                history_sources.extend(src.tolist());history_labels.extend(labels.tolist());history_sessions.extend([session]*len(src))
                h=json.loads((out/'feedback'/f'{name}_history_D{session}.json').read_text())
                assert h['official_train_indices']==history_sources and h['labels']==history_labels and h['feedback_session']==history_sessions
                assert h['n']==int(r['cumulative_coach_examples_after'])==len(history_sources)
                assert h['augmented_training_examples']==int(r['augmented_training_examples_after'])==len(T)+len(history_sources)
                assert int(r['unique_coach_source_ids_after'])==len(set(history_sources));accepted_feedback+=len(src)
            else:assert int(r['cumulative_coach_examples_after'])==len(history_sources)
        for session in sorted(set(int(r['session']) for r in ctrl if r['model']==name)):
            p=out/'control_logits'/f'{name}_session{session}.npz'
            if not p.exists():continue
            d=np.load(p);assert np.array_equal(d['labels'],y[C]);eligible=(d['clean_logits']>=0)==y[C]
            assert np.array_equal(eligible,d['eligible'])
            qs=[]
            for j,b in enumerate(d['budgets_255']):
                wrong=(d['attacked_logits'][j]>=0)!=y[C];q=float(np.mean([wrong[eligible&(y[C]==c)].mean() for c in [0,1]]));qs.append(q)
                cr=next(r for r in ctrl if r['model']==name and int(r['session'])==session and float(r['epsilon_255'])==b)
                close(q,cr['final_archive_balanced_asr']);assert d['linf_255'][j].max()<=b+2e-5;control_queries+=1
            chosen=float(min(b for b,q in zip(d['budgets_255'],qs) if q>=.8))
            fr=next(r for r in feedback if r['model']==name and int(r['session'])==session);close(chosen,fr['epsilon_255'])
        for kind,allrows,expected_y in [('validation',validation,valy[V]),('test',tests,testy)]:
            fixed_baseline=None
            for r in ss:
                session=int(r['session']);attempt=int(r['accepted_attempt'])
                tag=f'{name}_D{session}' if kind=='test' or session==0 else f'{name}_session{session}_attempt{attempt}'
                d=np.load(out/f'{kind}_logits'/f'{tag}.npz');assert np.array_equal(d['labels'],expected_y)
                current=(d['clean_logits']>=0)==expected_y
                if fixed_baseline is None:fixed_baseline=current.copy()
                assert np.array_equal(current,d['current_correct']) and np.array_equal(fixed_baseline,d['baseline_correct'])
                original_margin=-(2*expected_y-1)*d['clean_logits'];previous=original_margin
                modelrows=[z for z in allrows if z['model']==name and int(z['session'])==session]
                assert len(modelrows)==len(d['epsilon_255'])
                for j,b in enumerate(d['epsilon_255']):
                    cr=next(z for z in modelrows if float(z['epsilon_255'])==b);z=d['attacked_logits'][j]
                    close(bacc(z,expected_y),cr['full_balanced_accuracy']);close(accuracy_score(expected_y,z>=0),cr['full_accuracy'])
                    margin=-(2*expected_y-1)*z;assert np.all(margin>=previous-1e-5);previous=margin
                    assert d['linf_255'][j].max()<=b+2e-5
                    wrong=(z>=0)!=expected_y
                    for mask,col in [(current,'conditional_balanced_asr'),(fixed_baseline,'baseline_correct_balanced_failure_rate')]:
                        q=float(np.mean([wrong[mask&(expected_y==c)].mean() for c in [0,1]]));close(q,cr[col])
                    curve_rows+=1
                if kind=='validation':close(np.mean([float(z['full_balanced_accuracy']) for z in modelrows if float(z['epsilon_255'])>0]),r['validation_mean_robust_BA'])
        chosen=max(ss,key=lambda r:(float(r['validation_mean_robust_BA']),float(r['V_balanced_accuracy']),-int(r['session'])))
        sel=json.loads((out/f'{name}_selection.json').read_text());assert sel['selected_session']==int(chosen['session'])
    costs=json.loads((out/'costs.json').read_text())
    assert costs['baseline_training_examples']==len(T)*10*2
    assert costs['baseline_optimizer_steps']==int(np.ceil(len(T)/64))*10*2
    assert costs['gym_training_examples']==sum(int(r['training_examples']) for r in attempts)
    assert costs['gym_optimizer_steps']==sum(int(r['steps']) for r in attempts)
    assert costs['feedback_gradient_image_evaluations']==len(feedback)*512*40
    assert costs['control_gradient_image_evaluations']==sum(int(r['gradient_image_evaluations']) for r in ctrl)
    assert costs['validation_gradient_image_evaluations']==(2+len(attempts))*516*40*4
    assert costs['test_gradient_image_evaluations']==sum((v+1)*624*40*5 for v in complete['accepted_sessions'].values())
    report={'status':'passed','accepted_sessions':complete['accepted_sessions'],'clean_checkpoint_evaluations':clean_evaluations,'curve_rows':curve_rows,
      'control_queries':control_queries,'generated_corrected_label_examples':feedback_count,'accepted_cumulative_coach_examples':accepted_feedback,
      'checks':['group split and T-only normalization','original-T source identities and labels','clean-correct and flip eligibility','actual adversarial tensor norms/ranges','cumulative originalT+all accepted coach augmentation','attempt guards and accepted checkpoints','fixed-cohort clean and robust metrics from logits','conditional/fixed-baseline attack metrics','control budget selection','validation-only checkpoint selection includingD0','training and gradient cost reconciliation','executed script hash']}
    write=out/'implementation_verification.json';write.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
