#!/usr/bin/env python3
"""Read-only, shared APGD-CE evaluation of frozen Original Gym and Smart Gym checkpoints.

No training or model selection. Uses official test set only after selections are frozen.
Checkpoints must exist: metric archives cannot be attacked without weights.
"""
import argparse, csv, hashlib, importlib.util, json, sys, time
from pathlib import Path

import numpy as np
import torch


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()


def load_study(path):
    spec=importlib.util.spec_from_file_location('independent_study',path/'run_study.py')
    if spec is None or spec.loader is None: raise RuntimeError(f'Cannot load run_study.py from {path}')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def load_checkpoint_model(checkpoint,study,device,expected_name):
    try: cp=torch.load(checkpoint,map_location='cpu',weights_only=True)
    except Exception as e: raise RuntimeError(f'Cannot load {checkpoint}: {e}') from e
    if cp.get('name') != expected_name:
        raise ValueError(f'Checkpoint model name mismatch: {checkpoint}: {cp.get("name")!r} vs {expected_name!r}')
    model=study.BinaryModel(cp['name'],**cp['norm']).to(device)
    model.load_state_dict(cp['state_dict'],strict=True)
    model.eval().requires_grad_(False)
    return model


def predict(model,x,device,batch_size):
    logits=[]
    with torch.inference_mode():
        for start in range(0,len(x),batch_size):
            logits.append(model(x[start:start+batch_size].to(device)).reshape(-1).cpu().numpy())
    return np.concatenate(logits)


def scores(z,y,base_correct):
    p=(z>=0).astype(np.int64)
    recalls=[];success=[]
    for c in (0,1):
        cls=(y==c)
        recalls.append(float(np.mean(p[cls]==c)))
        eligible=cls & base_correct
        success.append(float(np.mean(p[eligible]!=c)) if eligible.any() else None)
    return dict(accuracy=float((p==y).mean()),balanced_accuracy=float(np.mean(recalls)),
                recall_normal=recalls[0],recall_pneumonia=recalls[1],
                asr_normal=success[0],asr_pneumonia=success[1],
                conditional_balanced_asr=float(np.mean(success)) if all(s is not None for s in success) else None,
                eligible_normal=int(((y==0)&base_correct).sum()),
                eligible_pneumonia=int(((y==1)&base_correct).sum()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True,help='AICCO project root')
    ap.add_argument('--original-results',type=Path,default=None,help='Original Gym reproduction results directory (default: Smart Gym results/original_gym_reproduction_seed42)')
    ap.add_argument('--out',type=Path,required=True,help='NEW output directory; will not overwrite')
    ap.add_argument('--models',nargs='+',choices=['compact_cnn','resnet18'],default=['compact_cnn','resnet18'])
    ap.add_argument('--epsilons',nargs='+',type=float,default=[0,1,2,4],help='epsilon in pixel /255 units')
    ap.add_argument('--steps',type=int,default=40)
    ap.add_argument('--batch-size',type=int,default=32)
    ap.add_argument('--seed',type=int,default=20261028)
    ap.add_argument('--check-only',action='store_true',help='Check available checkpoints without GPU execution')
    args=ap.parse_args()
    if args.steps<1 or args.batch_size<1 or any(b<0 or b>255 for b in args.epsilons):ap.error('Invalid attack settings')
    original=args.root/'EVOLEARN-Adversarial-Gym'
    smart=args.root/'EVOLEARN-Smart-Adversarial-Gym'
    experiments={
        'Original Gym':args.original_results if args.original_results is not None else smart/'results'/'original_gym_reproduction_seed42',
        'Smart Gym Compact':smart/'results'/'smart_gym_compact_seed42_full',
        'Smart Gym ResNet18':smart/'results'/'smart_gym_resnet18_seed42_full',
    }
    cases=[];missing=[]
    for model_name in args.models:
        for method,result_dir in [('original',experiments['Original Gym']),('smart',experiments['Smart Gym Compact' if model_name=='compact_cnn' else 'Smart Gym ResNet18'])]:
            selection=result_dir/f'{model_name}_selection.json'
            if not selection.is_file():
                missing.append(f'MISSING selection: {selection}');continue
            selected=json.loads(selection.read_text())['selected_session']
            ckpt=result_dir/'checkpoints'/f'{model_name}_D{selected}.pt'
            if not ckpt.is_file(): missing.append(f'MISSING checkpoint: {ckpt}')
            else: cases.append((method,model_name,int(selected),ckpt))
    print('CHECKPOINT INVENTORY')
    for method,name,selected,path in cases:print(f'  FOUND {method:8} {name:12} D{selected}  {path}')
    for item in missing:print(' ',item)
    if missing:
        print('\nNo evaluation executed: fair comparison requires the actual saved weights for every selected model.')
        print('The professor\'s published metrics/NPZ logits alone cannot replace checkpoint weights.')
        return 2
    if args.check_only:
        print('\nAll selected checkpoints found. Ready for common APGD evaluation.');return 0
    if args.out.exists() and any(args.out.iterdir()):
        raise RuntimeError(f'Output directory must be empty/new: {args.out}')
    args.out.mkdir(parents=True,exist_ok=True)
    study=load_study(args.root/'EVOLEARN-Explaining-Adversarial-Attacks'/'code')
    data_path=original/'.reproduction'/'data'/'pneumoniamnist_128.npz'
    data=study.load_data(data_path)
    images,labels=data['test'];x=torch.from_numpy(images[:,None].astype(np.float32)/255.)
    y=np.asarray(labels,dtype=np.int64).reshape(-1)
    assert len(x)==len(y) and sorted(np.unique(y).tolist())==[0,1]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device!='cuda':raise RuntimeError('GPU required for this evaluation.')
    torch.set_num_threads(4)
    # Use the same independent APGD implementation for both methods.
    sys.path.insert(0,str(smart/'vendor'))
    sys.path.insert(0,str(smart/'code'))
    from smart_attack import apgd_ce_attack
    t0=time.perf_counter();rows=[]
    for method,name,selected,checkpoint in cases:
        print(f'\nEVALUATING {method} {name} D{selected}',flush=True)
        model=load_checkpoint_model(checkpoint,study,device,name)
        z_clean=predict(model,x,device,args.batch_size)
        correct=((z_clean>=0).astype(np.int64)==y)
        # The seed is identical for the same model & epsilon across methods.
        for budget in args.epsilons:
            start=time.perf_counter()
            if budget==0:z=z_clean.copy();max_norm=0.0
            else:
                batches=[];max_norm=0.0
                for lo in range(0,len(y),args.batch_size):
                    hi=min(lo+args.batch_size,len(y))
                    xx=x[lo:hi].to(device)
                    yy=torch.as_tensor(y[lo:hi],dtype=torch.long,device=device)
                    seed=args.seed+(['compact_cnn','resnet18'].index(name))*100000+int(round(budget*1000))+lo
                    adv=apgd_ce_attack(model,xx,yy,epsilon_255=budget,seed=seed,n_iter=args.steps,n_restarts=1)
                    max_norm=max(max_norm,float((adv-xx).abs().max().item()*255))
                    with torch.inference_mode():batches.append(model(adv).reshape(-1).cpu().numpy())
                z=np.concatenate(batches)
                if max_norm>budget+1e-3:raise AssertionError(f'Perturbation exceeded epsilon: {max_norm} vs {budget}')
            row=dict(method=method,model=name,checkpoint=f'{name}_D{selected}',epsilon_255=budget,
                     n_test=int(len(y)),max_realized_linf_255=max_norm,
                     elapsed_attack_seconds=time.perf_counter()-start,
                     **scores(z,y,correct))
            rows.append(row)
            print(f'  eps={budget:g}/255 clean_or_robust_BA={row["balanced_accuracy"]:.4f} '
                  f'ASR={row["conditional_balanced_asr"]:.4f}',flush=True)
        del model;torch.cuda.empty_cache()
    csv_path=args.out/'shared_apgd_test_curves.csv'
    with csv_path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    metadata={'eval_protocol':'Independent shared APGD-CE, same test images/grid/steps/seeds for original and smart; no training',
              'warning':'Official test split was used in earlier project exploration; these data are not pristine external validation. Do not tune on test results.',
              'models':args.models,'epsilons_255':args.epsilons,'steps':args.steps,
              'restarts':1,'batch_size':args.batch_size,'seed':args.seed,
              'dataset_sha256':sha256(data_path),
              'checkpoint_sha256':{f'{method}_{name}_D{sel}':sha256(p) for method,name,sel,p in cases},
              'total_elapsed_seconds':time.perf_counter()-t0,
              'versions':{'torch':torch.__version__,'numpy':np.__version__}}
    (args.out/'evaluation_protocol.json').write_text(json.dumps(metadata,indent=2))
    print(f'\nSUCCESS: {csv_path}',flush=True)
    return 0

if __name__=='__main__':sys.exit(main())
