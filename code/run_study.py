"""Reproducible exploratory PneumoniaMNIST128 classifier stress test.

Download the original NPZ from the URL in README; this script never downloads
weights or changes the official split. Run --phase prepare before GPU work.
"""
from pathlib import Path
import argparse, csv, hashlib, json, math, platform, random, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import torchvision
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix

EXPECTED_MD5 = "05b46931834c231683c68f40c47b2971"
GRID = [0., .5, 1., 2., 4., 8.]
MODELS = ["compact_cnn", "resnet18"]

def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def load_data(path):
    assert hashlib.md5(path.read_bytes()).hexdigest() == EXPECTED_MD5
    data = np.load(path)
    assert set(data.files) == {f"{s}_{v}" for s in ["train", "val", "test"] for v in ["images", "labels"]}
    result = {}
    for s, count in [("train",4708),("val",524),("test",624)]:
        x = data[f"{s}_images"]; y = data[f"{s}_labels"].reshape(-1)
        assert x.shape == (count,128,128) and x.dtype == np.uint8
        assert set(np.unique(y)) == {0,1}
        result[s] = (x,y)
    return result

def prepare(data, out):
    x = data["train"][0].astype(np.float64)/255
    norm = {"mean":float(x.mean()),"std":float(x.std())}
    del x
    hashes = {s:[hashlib.sha256(a.tobytes()).hexdigest() for a in data[s][0]] for s in data}
    duplicate_overlap = {}
    for a,b in [("train","val"),("train","test"),("val","test")]:
        duplicate_overlap[f"{a}_{b}"] = len(set(hashes[a]) & set(hashes[b]))
    excluded_val=[i for i,h in enumerate(hashes["val"]) if h in set(hashes["train"])]
    retained_val=np.array([i for i in range(len(hashes["val"])) if i not in excluded_val])
    obj = {
        "dataset":"PneumoniaMNIST+ 128x128", "md5":EXPECTED_MD5,
        "source":"https://zenodo.org/records/10519652/files/pneumoniamnist_128.npz?download=1",
        "metadata":"https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py",
        "label_mapping":{"0":"normal","1":"pneumonia"},
        "official_splits":{s:{"n":len(v[1]),"class_counts":np.bincount(v[1]).tolist()} for s,v in data.items()},
        "training_pixel_normalization":norm,
        "patient_provenance":"NPZ contains only image and label arrays; patient IDs and source filenames are absent. Patient-disjointness cannot be independently verified from this release. Exact resized-pixel duplicate check is not a patient-level audit.",
        "exact_pixel_hash_overlap":duplicate_overlap,
        "within_split_duplicate_counts":{s:len(h)-len(set(h)) for s,h in hashes.items()},
        "checkpoint_validation":{"excluded_official_val_indices":excluded_val,"retained_official_val_indices":retained_val.tolist(),"n":len(retained_val),"class_counts":np.bincount(data["val"][1][retained_val],minlength=2).tolist(),"rule":"Exclude every official validation image whose exact uint8 pixel hash occurs in training; rule applied before training/model selection."},
        "license":"CC BY 4.0", "clinical_use":False,
    }
    save_json(out/"dataset_audit.json",obj)
    return norm

class CompactCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for a,b in [(1,16),(16,32),(32,64)]:
            layers.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)])
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(1024,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,1))
    def forward(self,x): return self.net(x)

class BinaryModel(nn.Module):
    def __init__(self,name,mean,std):
        super().__init__()
        self.register_buffer("mean",torch.tensor(mean).reshape(1,1,1,1))
        self.register_buffer("std",torch.tensor(std).reshape(1,1,1,1))
        if name=="compact_cnn": self.net=CompactCNN()
        elif name=="resnet18":
            self.net=torchvision.models.resnet18(weights=None)
            self.net.conv1=nn.Conv2d(1,64,7,stride=2,padding=3,bias=False)
            self.net.fc=nn.Linear(self.net.fc.in_features,1)
        else: raise ValueError(name)
    def forward(self,x): return self.net((x-self.mean)/self.std).reshape(-1)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False

def loader(pair,batch,shuffle=False,seed=42):
    x,y=pair
    ds=TensorDataset(torch.from_numpy(x[:,None].astype(np.float32)/255),torch.from_numpy(y.astype(np.float32)))
    gen=torch.Generator().manual_seed(seed)
    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=0,pin_memory=True,generator=gen)

def evaluate(model, dl, device):
    model.eval(); vals=[]; ys=[]
    with torch.inference_mode():
        for x,y in dl:
            vals.extend(model(x.to(device)).cpu().numpy().tolist()); ys.extend(y.numpy().tolist())
    return np.asarray(vals),np.asarray(ys,dtype=int)

def metrics(z,y):
    p=(z>=0).astype(int)
    return {"accuracy":float(accuracy_score(y,p)),"balanced_accuracy":float(balanced_accuracy_score(y,p)),
            "auroc":float(roc_auc_score(y,z)),"confusion_matrix_rows_true_cols_pred":confusion_matrix(y,p,labels=[0,1]).tolist(),
            "class_recall":[float((p[y==c]==c).mean()) for c in [0,1]],"n":len(y)}

def train_model(name,data,norm,out,args,device):
    seed_all(args.seed)
    model=BinaryModel(name,**norm).to(device)
    tr=loader(data["train"],args.batch_size,True,args.seed)
    audit=json.loads((out/"dataset_audit.json").read_text())
    retained=np.array(audit["checkpoint_validation"]["retained_official_val_indices"])
    vl=loader((data["val"][0][retained],data["val"][1][retained]),args.batch_size)
    neg,pos=np.bincount(data["train"][1])
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg/pos,device=device))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs)
    history=[]; best=(-1.,-1.); started=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train(); loss_sum=0.
        for x,y in tr:
            x=x.to(device); y=y.to(device)
            opt.zero_grad(set_to_none=True); loss=criterion(model(x),y); loss.backward(); opt.step()
            loss_sum+=float(loss.detach())*len(y)
        z,y=evaluate(model,vl,device); m=metrics(z,y)
        row={"epoch":epoch,"training_loss":loss_sum/len(tr.dataset),"validation_balanced_accuracy":m["balanced_accuracy"],"validation_auroc":m["auroc"],"validation_accuracy":m["accuracy"],"lr":opt.param_groups[0]["lr"]}
        history.append(row)
        key=(m["balanced_accuracy"],m["auroc"])
        if key>best:
            best=key
            torch.save({"name":name,"state_dict":model.state_dict(),"norm":norm,"epoch":epoch,"validation_metrics":m,"seed":args.seed},out/f"{name}.pt")
        scheduler.step()
        print(name,"epoch",epoch,"loss",round(row["training_loss"],4),"val BA",round(m["balanced_accuracy"],4),flush=True)
    write_csv(out/f"{name}_training.csv",history)
    save_json(out/f"{name}_training.json",{"history":history,"seconds":time.perf_counter()-started,"parameter_count":sum(p.numel() for p in model.parameters()),"seed":args.seed,"class_weight_positive":float(neg/pos),"epochs":args.epochs,"batch_size":args.batch_size,"optimizer":"AdamW lr=0.001 weight_decay=0.0001; cosine annealing over fixed epochs","augmentation":"none","selection":"maximum validation balanced accuracy after excluding 8 official validation images whose exact pixel hashes occur in training (516 remain); ties by AUROC then earliest epoch","training":"from scratch; no external weights; float32; TF32 disabled"})
    del model
    torch.cuda.empty_cache()

def load_model(name,out,device):
    cp=torch.load(out/f"{name}.pt",map_location=device,weights_only=False)
    model=BinaryModel(name,**cp["norm"]).to(device)
    model.load_state_dict(cp["state_dict"]); model.eval(); model.requires_grad_(False)
    return model,cp

def pgd(model,x,y,eps,steps,seed,previous=None):
    """Highest incorrect-class margin over clean/prior and every iterate/start."""
    sign=2*y-1
    with torch.no_grad():
        best=x.clone(); best_score=-sign*model(x)
        if previous is not None:
            prev_score=-sign*model(previous)
            better=prev_score>best_score
            best[better]=previous[better]; best_score=torch.maximum(best_score,prev_score)
    gen=torch.Generator(device=x.device).manual_seed(seed)
    alpha=eps/4
    for start in ["zero","random"]:
        if start=="zero": cur=x.clone()
        else: cur=(x+(torch.rand(x.shape,device=x.device,generator=gen)*2-1)*eps).clamp(0,1)
        for iteration in range(steps+1):
            cur=cur.detach().requires_grad_(iteration<steps)
            z=model(cur); score=-sign*z
            with torch.no_grad():
                better=score>best_score
                best[better]=cur.detach()[better]; best_score=torch.maximum(best_score,score.detach())
            if iteration==steps: break
            grad=torch.autograd.grad(score.sum(),cur)[0]
            with torch.no_grad():
                cur=x+(cur+alpha*grad.sign()-x).clamp(-eps,eps)
                cur=cur.clamp(0,1)
    with torch.no_grad(): bz=model(best)
    return best.detach(),bz.detach()

def nondominated(rows,key):
    for p in rows:
        p[f"nondominated_{key}"]=not any(q["epsilon_255"]<=p["epsilon_255"] and q[key]>=p[key] and (q["epsilon_255"]<p["epsilon_255"] or q[key]>p[key]) for q in rows)

def attacks(data,out,args,device):
    x=torch.from_numpy(data["test"][0][:,None].astype(np.float32)/255)
    y=data["test"][1]; yt=torch.from_numpy(y.astype(np.float32)).to(device)
    clean={}; models_meta={}
    for name in MODELS:
        model,cp=load_model(name,out,device)
        z,eval_y=evaluate(model,loader(data["test"],args.batch_size),device)
        assert np.array_equal(y,eval_y)
        clean[name]=z
        models_meta[name]={"clean":metrics(z,y),"selected_epoch":cp["epoch"],"validation_metrics":cp["validation_metrics"]}
        del model
    common=np.ones(len(y),dtype=bool)
    for z in clean.values(): common &= (z>=0)==y
    save_json(out/"clean_results.json",{"models":models_meta,"common_correct_count":int(common.sum()),"common_correct_class_counts":np.bincount(y[common],minlength=2).tolist()})
    allrows=[]; fronts=[]
    for name in MODELS:
        model,_=load_model(name,out,device); clean_z=clean[name]; correct=((clean_z>=0)==y)
        prev=x.clone(); model_front=[]; selected=False; start_time=time.perf_counter()
        for budget_i,budget in enumerate(GRID):
            advs=[]; logits=[]
            for lo in range(0,len(y),args.attack_batch_size):
                hi=min(len(y),lo+args.attack_batch_size)
                if budget==0:
                    adv=x[lo:hi].clone(); z=torch.from_numpy(clean_z[lo:hi])
                else:
                    adv,z=pgd(model,x[lo:hi].to(device),yt[lo:hi],budget/255,args.steps,args.seed+budget_i*10000+lo,previous=prev[lo:hi].to(device))
                    adv=adv.cpu(); z=z.cpu()
                advs.append(adv); logits.append(z)
            adv=torch.cat(advs); adv_z=torch.cat(logits).numpy(); prev=adv.clone()
            delta=(adv-x).numpy(); linf=np.max(np.abs(delta),axis=(1,2,3))*255
            assert float(linf.max())<=budget+2e-5
            assert 0<=float(adv.min())<=float(adv.max())<=1
            success=((adv_z>=0)!=y)&correct
            basr=float(np.mean([success[correct&(y==c)].mean() for c in [0,1]]))
            common_basr=float(np.mean([success[common&(y==c)].mean() for c in [0,1]]))
            row={"model":name,"epsilon_255":budget,"asr":float(success[correct].mean()),"balanced_asr":basr,
                 "common_asr":float(success[common].mean()),"common_balanced_asr":common_basr,
                 "robust_accuracy":float(((adv_z>=0)==y).mean()),"correct_cohort_n":int(correct.sum()),
                 "correct_cohort_class0":int((correct&(y==0)).sum()),"correct_cohort_class1":int((correct&(y==1)).sum()),
                 "common_cohort_n":int(common.sum()),"mean_realized_linf_255":float(linf.mean()),"max_realized_linf_255":float(linf.max()),
                 "success_class0":float(success[correct&(y==0)].mean()),"success_class1":float(success[correct&(y==1)].mean()),
                 "gradient_image_evaluations":0 if budget==0 else len(y)*args.steps*2,
                 "gradient_batch_calls":0 if budget==0 else math.ceil(len(y)/args.attack_batch_size)*args.steps*2}
            model_front.append(row)
            for i in range(len(y)):
                allrows.append({"model":name,"test_index":i,"true_class":int(y[i]),"epsilon_255":budget,"clean_logit_pneumonia":float(clean_z[i]),"attacked_logit_pneumonia":float(adv_z[i]),"clean_correct":bool(correct[i]),"common_clean_correct":bool(common[i]),"attack_success":bool(success[i]),"linf_255":float(linf[i]),"mean_absolute_delta_255":float(np.abs(delta[i]).mean()*255)})
            if budget in [4.,8.] and not selected:
                candidates=np.where(success & (y==1))[0]
                if len(candidates):
                    i=int(candidates[0]); selected=True
                    np.savez_compressed(out/f"{name}_attack.npz",clean=x[i].numpy(),attacked=adv[i].numpy())
                    save_json(out/f"{name}_attack.json",{"task":name,"class_true":"pneumonia","class_alternative":"normal","test_index":i,"grid_size":4,"clean_logit":float(clean_z[i]),"attacked_logit":float(adv_z[i]),"epsilon_255":budget,"linf_255":float(linf[i]),"mean_abs_255":float(np.abs(delta[i]).mean()*255),"clean_probability":float(1/(1+np.exp(-clean_z[i]))),"attacked_probability":float(1/(1+np.exp(-adv_z[i]))),"steps":args.steps,"starts":"zero and uniform random; best signed-margin iterate with lower-budget archive retained","selection":"First official test index among successful clean-correct pneumonia cases at predeclared 4/255; 8/255 fallback only if none at 4/255. Descriptive, not representative.","model_checkpoint_sha256":hashlib.sha256((out/f"{name}.pt").read_bytes()).hexdigest()})
            print(name,"epsilon255",budget,"BASR",round(basr,4),"common BASR",round(common_basr,4),"seconds",round(time.perf_counter()-start_time,1),flush=True)
        nondominated(model_front,"balanced_asr"); nondominated(model_front,"common_balanced_asr")
        fronts.extend(model_front)
        if not selected: save_json(out/f"{name}_case_unavailable.json",{"reason":"No successful positive test case at predeclared 4 or 8/255."})
        del model; torch.cuda.empty_cache()
    write_csv(out/"per_image_results.csv",allrows); write_csv(out/"pareto_fronts.csv",fronts)
    save_json(out/"results.json",{"models":models_meta,"fronts":fronts,"common_correct_count":int(common.sum()),"common_correct_class_counts":np.bincount(y[common],minlength=2).tolist(),"total_gradient_image_evaluations":sum(r["gradient_image_evaluations"] for r in fronts),"total_gradient_batch_calls":sum(r["gradient_batch_calls"] for r in fronts),"claim":"Empirical nondominated PGD budget sweep; no globally optimal or ANN-learned front claim."})

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True); ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument("--phase",choices=["prepare","train","attack","all"],default="all")
    ap.add_argument("--epochs",type=int,default=10); ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--batch-size",type=int,default=64); ap.add_argument("--attack-batch-size",type=int,default=32)
    ap.add_argument("--steps",type=int,default=20); args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4)
    data=load_data(args.data); norm=prepare(data,args.out)
    if args.phase=="prepare": print(json.dumps(norm),flush=True); return
    assert torch.cuda.is_available(),"GPU expected; explicitly modify for CPU if desired"
    device="cuda"; seed_all(args.seed)
    save_json(args.out/"protocol.json",{"seed":args.seed,"epochs":args.epochs,"batch_size":args.batch_size,"attack_batch_size":args.attack_batch_size,"epsilon_255":GRID,"attack_steps":args.steps,"attack_alpha":"epsilon/4","attack_restarts":2,"attack_objective":"maximize negative true-class signed logit margin; binary BCE has the same gradient sign","attack_candidate_selection":"best margin over all iterates of zero/random starts, clean image and lower-budget archive; eval mode frozen models","evaluation":"all 624 official test images; ASR conditioned on clean correctness; class-balanced ASR; common correct cohort comparison","checkpoint_selection":"516 validation images after excluding 8 exact training pixel duplicates; balanced accuracy; ties AUROC then earliest epoch","threshold":"raw pneumonia logit >=0 predicts pneumonia (probability >=0.5); fixed before test","precision":"float32; TF32 disabled; no mixed precision","python":platform.python_version(),"torch":torch.__version__,"torchvision":torchvision.__version__,"numpy":np.__version__,"gpu":torch.cuda.get_device_name(0),"study_level":"single-seed exploratory application; training and attacks executed; no ANN adversary training or coevolution"})
    if args.phase in ["all","train"]:
        for name in MODELS: train_model(name,data,norm,args.out,args,device)
    if args.phase in ["all","attack"]: attacks(data,args.out,args,device)

if __name__=="__main__": main()
