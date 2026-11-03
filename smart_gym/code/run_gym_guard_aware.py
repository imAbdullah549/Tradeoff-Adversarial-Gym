"""Experimental Smart Gym variant: guarded defender-update retries.

Leaves the original professor Gym, the Smart class-aware controller, clean
accuracy guards, feedback sampling mixture, and validation attack untouched.
Adds optional lower-step/lower-learning-rate defender attempts AFTER both
original update attempts fail. Stronger feedback APGD from Session 2 onward
is an independent, opt-in ablation, not the recommended first run.

This is a new experimental treatment, not the original published Gym method.
"""
from pathlib import Path
import argparse, copy, csv, hashlib, importlib.util, json, platform, random, sys, time
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch import nn
# Load the local vendored AutoAttack and our independent controller code.
SMART_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SMART_ROOT / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from smart_attack import apgd_ce_attack
from smart_controller import ClassAwareAPGDController, ControllerConfig
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix

NAMES=["compact_cnn","resnet18"]
VGRID=[0.,.5,1.,2.,4.]
TESTGRID=[0.,.5,1.,2.,4.,8.]
CONTROLGRID=[0.,.5,1.,2.,4.,8.]

def write_json(p,v): p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf-8")
def write_csv(p,rows):
    if not rows:return
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metric(z,y):
    pred=z>=0
    return {"accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),
      "auroc":float(roc_auc_score(y,z)),"confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist(),"n":len(y)}
def prep_split(data,out):
    images,labels=data["train"];labels=labels.astype(np.int64)
    groups={}
    for i,x in enumerate(images):groups.setdefault(hashlib.sha256(x.tobytes()).hexdigest(),[]).append(i)
    keys=sorted(groups)
    assert all(len(set(labels[groups[k]]))==1 for k in keys),"Conflicting exact-duplicate labels"
    glabel=np.array([labels[groups[k][0]] for k in keys])
    tk,pk=train_test_split(keys,test_size=.2,stratify=glabel,random_state=42)
    T=np.array(sorted(i for k in tk for i in groups[k])); P=np.array(sorted(i for k in pk for i in groups[k]))
    assert not set(tk)&set(pk) and len(T)+len(P)==4708
    known=set(groups);V=np.array([i for i,x in enumerate(data["val"][0]) if hashlib.sha256(x.tobytes()).hexdigest() not in known])
    assert len(V)==516
    rng=np.random.default_rng(4200)
    C=np.concatenate([rng.permutation(P[labels[P]==c])[:128] for c in [0,1]])
    assert np.bincount(labels[C]).tolist()==[128,128]
    prng=np.random.default_rng(5200)
    priorities={str(c):prng.permutation(T[labels[T]==c]).tolist() for c in [0,1]}
    x=images[T].astype(np.float64)/255
    norm={"mean":float(x.mean()),"std":float(x.std())};del x
    obj={"split_seed":42,"split_unit":"exact uint8 image-hash groups; stratified by group class label; 20% of groups in P",
      "T_indices":T.tolist(),"P_indices":P.tolist(),"control_panel_indices":C.tolist(),"validation_indices":V.tolist(),
      "feedback_class_priorities":priorities,"norm_fit_on_T_only":norm,
      "counts":{k:{"n":len(ids),"class_counts":np.bincount(labels[ids],minlength=2).tolist()} for k,ids in [("T",T),("P",P),("control",C)]},
      "validation_n":len(V),"patient_provenance":"No patient IDs in NPZ. Exact-pixel grouping prevents pixel-identical T/P overlap but does not verify patient disjointness.",
      "test_role":"Official test is never accessed by session control/training/guard/selection. It was used by earlier exploratory studies in this project; final curves here are a new frozen-protocol evaluation, not a pristine external validation."}
    write_json(out/"split.json",obj)
    return T,P,C,V,norm,priorities

class Runner:
    def __init__(self,args,study):
        self.a=args;self.s=study;self.out=args.out;self.device="cuda";self.start=time.perf_counter()
        self.cost={"baseline_training_examples":0,"baseline_optimizer_steps":0,"gym_training_examples":0,"gym_optimizer_steps":0,
          "control_gradient_image_evaluations":0,"feedback_gradient_image_evaluations":0,"validation_gradient_image_evaluations":0,"test_gradient_image_evaluations":0}
        self.attempts=[];self.sessions=[];self.valcurves=[];self.controlrows=[];self.feedbackrows=[];self.testcurves=[]
    def flush(self):
        for name,rows in [("attempts",self.attempts),("sessions",self.sessions),("validation_curves",self.valcurves),("control_queries",self.controlrows),("feedback_sessions",self.feedbackrows),("test_curves",self.testcurves)]:write_csv(self.out/f"{name}.csv",rows)
        write_json(self.out/"costs.json",{**self.cost,"elapsed_seconds":time.perf_counter()-self.start})
    def predict(self,model,x,batch=64):
        model.eval();ret=[]
        with torch.inference_mode():
            for lo in range(0,len(x),batch):ret.append(model(x[lo:lo+batch].to(self.device)).cpu().numpy())
        return np.concatenate(ret)
    def clean_metrics(self,model,data,T,P,V,tag):
        zall=self.predict(model,torch.from_numpy(data["train"][0][:,None].astype(np.float32)/255))
        vz=self.predict(model,torch.from_numpy(data["val"][0][V,None].astype(np.float32)/255))
        y=data["train"][1].astype(np.int64);vy=data["val"][1][V].astype(np.int64)
        results={"T":metric(zall[T],y[T]),"P":metric(zall[P],y[P]),"original_train":metric(zall,y),"V":metric(vz,vy)}
        np.savez_compressed(self.out/"clean_logits"/f"{tag}.npz",official_train_logits=zall,official_train_labels=y,T_indices=T,P_indices=P,
                            validation_logits=vz,validation_labels=vy,validation_indices=V)
        return results,zall,vz
    def attack(self,model,x,y,budget,seed,kind,previous=None,n_steps=None):
        """Fresh APGD-CE for feedback, validation, and final evaluation.

        `previous` is deliberately ignored: unlike the professor's PGD, this
        APGD helper has no verified cross-epsilon warm-start implementation.
        Every attack begins from an original clean image. Control selection is
        handled separately by ClassAwareAPGDController.
        """
        if budget == 0:
            return x.clone(), self.predict(model,x), np.zeros(len(y))
        model.eval(); model.requires_grad_(False)
        advs=[];zs=[]
        steps=self.a.apgd_steps if n_steps is None else int(n_steps)
        for lo in range(0,len(y),32):
            hi=min(lo+32,len(y))
            chunk=x[lo:hi].to(self.device)
            yy=torch.tensor(y[lo:hi],dtype=torch.long,device=self.device)
            adv=apgd_ce_attack(model,chunk,yy,epsilon_255=float(budget),
                  seed=seed+lo,n_iter=steps,n_restarts=1)
            with torch.no_grad(): z=model(adv).reshape(-1)
            advs.append(adv.detach().cpu());zs.append(z.detach().cpu().numpy())
        adv=torch.cat(advs);z=np.concatenate(zs)
        norm=(adv-x).abs().flatten(1).max(1).values.numpy().astype(np.float64)*255
        assert norm.max()<=budget+2e-5 and float(adv.min())>=0 and float(adv.max())<=1
        # Proxy only: APGD internally performs additional evaluations.
        self.cost[f"{kind}_gradient_image_evaluations"]+=len(y)*steps
        return adv,z,norm
    def curve(self,model,x,y,grid,seed,kind,name,session,tag,fixed_correct=None):
        clean=self.predict(model,x);correct=(clean>=0)==y
        if fixed_correct is None:fixed_correct=correct.copy()
        rows=[];zs=[];norms=[];previous=None
        for j,b in enumerate(grid):
            if b==0:adv=x.clone();z=clean.copy();norm=np.zeros(len(y))
            else:adv,z,norm=self.attack(model,x,y,b,seed+j*10000,kind,previous)
            previous=adv;wrong=(z>=0)!=y;rob=metric(z,y)
            def rate(mask):
                return float(np.mean([wrong[mask&(y==c)].mean() for c in [0,1]])) if all((mask&(y==c)).any() for c in [0,1]) else None
            row={"model":name,"session":session,"tag":tag,"epsilon_255":b,"full_accuracy":rob["accuracy"],"full_balanced_accuracy":rob["balanced_accuracy"],
              "conditional_balanced_asr":rate(correct),"conditional_asr":float(wrong[correct].mean()) if correct.any() else None,
              "eligible_normal":int((correct&(y==0)).sum()),"eligible_pneumonia":int((correct&(y==1)).sum()),
              "baseline_correct_balanced_failure_rate":rate(fixed_correct),"baseline_correct_normal":int((fixed_correct&(y==0)).sum()),"baseline_correct_pneumonia":int((fixed_correct&(y==1)).sum()),
              "max_realized_linf_255":float(norm.max()),"gradient_image_evaluations":0 if b==0 else len(y)*self.a.apgd_steps}
            rows.append(row);zs.append(z);norms.append(norm)
        np.savez_compressed(self.out/f"{kind}_logits"/f"{tag}.npz",labels=y,clean_logits=clean,attacked_logits=np.stack(zs),epsilon_255=np.array(grid),linf_255=np.stack(norms),current_correct=correct,baseline_correct=fixed_correct)
        return rows,float(np.mean([r["full_balanced_accuracy"] for r in rows if r["epsilon_255"]>0])),correct
    def control(self,model,x,y,name,session):
        """Choose per-session epsilon using class-aware APGD; save full trace."""
        model.eval();model.requires_grad_(False)
        cfg=ControllerConfig(seed=42 + session*100000 + NAMES.index(name)*1000000)
        controller=ClassAwareAPGDController(cfg)
        logdir=self.out/"smart_control"/f"{name}_session{session}"
        report=controller.select_budget(model,x,y,output_dir=logdir)
        self.cost["control_gradient_image_evaluations"]+=report["gradient_image_evaluations"]
        for i,q in enumerate(report["queries"]):
            self.controlrows.append({"model":name,"session":session,
                "query":i,"phase":"smart_apgd","epsilon_255":q["epsilon_255"],
                "balanced_asr":q["balanced_asr"],"normal_asr":q["normal_asr"],
                "pneumonia_asr":q["pneumonia_asr"],"passing":q["passing"],
                "eligible_normal":q["eligible_normal"],"eligible_pneumonia":q["eligible_pneumonia"],
                "success_normal":q["success_normal"],"success_pneumonia":q["success_pneumonia"],
                "gradient_image_evaluations":sum(a["attacked_images"]*a["steps"] for a in q["attempts"])})
        self.flush()
        epsilon=report["selected_epsilon_255"]
        if epsilon is None:return None
        z=self.predict(model,x)
        eligible=((z>=0)==y)
        print(name,"SESSION",session,"SMART EPS",epsilon,
              "NORMAL",round(report["selected_normal_asr"],4),
              "PNEUMONIA",round(report["selected_pneumonia_asr"],4),flush=True)
        return float(epsilon),float(report["selected_balanced_asr"]),eligible
    def train_baseline(self,name,ti,ty,vi,vy,norm):
        self.s.seed_all(42);model=self.s.BinaryModel(name,**norm).to(self.device)
        ds=torch.utils.data.TensorDataset(ti,torch.tensor(ty,dtype=torch.float32))
        dl=torch.utils.data.DataLoader(ds,batch_size=64,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(42))
        count=np.bincount(ty);criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(count[0]/count[1],device=self.device))
        opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,10)
        best=(-1.,-1.);hist=[]
        for epoch in range(1,11):
            model.train();model.requires_grad_(True);total=0
            for x,y in dl:
                opt.zero_grad(set_to_none=True);loss=criterion(model(x.to(self.device)),y.to(self.device));loss.backward();opt.step();total+=float(loss.detach())*len(y)
                self.cost["baseline_training_examples"]+=len(y);self.cost["baseline_optimizer_steps"]+=1
            m=metric(self.predict(model,vi),vy);key=(m["balanced_accuracy"],m["auroc"])
            hist.append({"epoch":epoch,"loss":total/len(ti),"validation_balanced_accuracy":m["balanced_accuracy"],"validation_auroc":m["auroc"]})
            if key>best:
                best=key;torch.save({"name":name,"state_dict":model.state_dict(),"norm":norm,"epoch":epoch,"validation_metrics":m,"seed":42},self.out/"checkpoints"/f"{name}_D0.pt")
            sched.step();print(name,"baseline epoch",epoch,"VBA",round(key[0],4),flush=True)
        write_csv(self.out/f"{name}_baseline_training.csv",hist)
        cp=torch.load(self.out/"checkpoints"/f"{name}_D0.pt",map_location=self.device,weights_only=False);model.load_state_dict(cp["state_dict"])
        return model
    def gym_update(self,model,opt,ti,ty,current,history,steps,lr,seed):
        self.s.seed_all(seed);rng=np.random.default_rng(seed)
        model.train();model.requires_grad_(True)
        for group in opt.param_groups:group["lr"]=lr
        def sample(x,y,n):
            idx=np.concatenate([rng.choice(np.flatnonzero(y==c),n//2,replace=True) for c in [0,1]])
            return x[idx],torch.tensor(y[idx],dtype=torch.float32)
        losses=[]
        for _ in range(steps):
            parts=[sample(ti,ty,32),sample(current["x"],current["y"],16 if len(history["y"]) else 32)]
            if len(history["y"]):parts.append(sample(history["x"],history["y"],16))
            x=torch.cat([p[0] for p in parts]).to(self.device);y=torch.cat([p[1] for p in parts]).to(self.device)
            perm=torch.randperm(len(y),device=self.device);x=x[perm];y=y[perm]
            opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(model(x),y);loss.backward();opt.step()
            losses.append(float(loss.detach()));self.cost["gym_training_examples"]+=len(y);self.cost["gym_optimizer_steps"]+=1
        return float(np.mean(losses))
    def save_session(self,name,session,m,rmean,epsilon,attempt):
        row={"model":name,"session":session,"accepted_attempt":attempt,"selected_control_epsilon_255":epsilon,"validation_mean_robust_BA":rmean}
        for k,v in m.items():
            for metric_name in ["accuracy","balanced_accuracy","auroc"]:row[f"{k}_{metric_name}"]=v[metric_name]
        self.sessions.append(row);self.flush()
    def run_model(self,name,data,T,P,C,V,norm,priorities):
        images,yy=data["train"];yy=yy.astype(np.int64)
        ti=torch.from_numpy(images[T,None].astype(np.float32)/255);ty=yy[T]
        vi=torch.from_numpy(data["val"][0][V,None].astype(np.float32)/255);vy=data["val"][1][V].astype(np.int64)
        ci=torch.from_numpy(images[C,None].astype(np.float32)/255);cy=yy[C]
        model=self.train_baseline(name,ti,ty,vi,vy,norm)
        base,train_z,vz=self.clean_metrics(model,data,T,P,V,f"{name}_D0")
        vrows,rmean,baseline_vcorrect=self.curve(model,vi,vy,VGRID,2000000,"validation",name,0,f"{name}_D0")
        self.valcurves.extend(vrows);self.save_session(name,0,base,rmean,0,0)
        print(name,"BASELINE",json.dumps({"TBA":base['T']['balanced_accuracy'],"PBA":base['P']['balanced_accuracy'],"VBA":base['V']['balanced_accuracy'],"Rmean":rmean}),flush=True)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
        history={"x":torch.empty((0,1,128,128)),"y":np.array([],dtype=np.int64),"source":np.array([],dtype=np.int64),"session":np.array([],dtype=np.int64)}
        accepted=0;total_attempts=0;reason=f"{self.a.max_sessions} requested coaching sessions processed"
        for session in range(1,self.a.max_sessions+1):
            controlled=self.control(model,ci,cy,name,session)
            if controlled is None:reason="no evaluated control policy reached 80% BASR";break
            epsilon,controlq,eligibility=controlled
            train_z=self.predict(model,torch.from_numpy(images[:,None].astype(np.float32)/255))
            pool=[]
            for c in [0,1]:
                eligible=[i for i in priorities[str(c)] if (train_z[i]>=0)==bool(c)]
                if len(eligible)<256:raise RuntimeError("Insufficient clean-correct fitting feedback pool")
                pool.extend(eligible[:256])
            pool=np.array(pool);fy=yy[pool];fx=torch.from_numpy(images[pool,None].astype(np.float32)/255)
            assert np.all((train_z[pool]>=0)==fy)
            assert np.array_equal(fy,yy[pool]) and set(pool).issubset(set(T))
            # Distinct knob: feedback attacks may become stronger from Session 2;
            # validation and test attacks ALWAYS keep their fixed APGD settings.
            feedback_steps = (self.a.later_feedback_steps if session >= 2 else self.a.apgd_steps)
            adv,az,anorm=self.attack(model,fx,fy,epsilon,3000000+session*100000,
                                     "feedback",n_steps=feedback_steps)
            success=(az>=0)!=fy
            if not all((success&(fy==c)).any() for c in [0,1]):reason="feedback has no successful example in one class";break
            current={"x":adv[success],"y":fy[success],"source":pool[success],"session":np.full(success.sum(),session,dtype=np.int64)}
            assert np.array_equal(current["y"],yy[current["source"]])
            assert np.all((train_z[current["source"]]>=0)==current["y"])
            assert np.all((az[success]>=0)!=current["y"])
            np.savez_compressed(self.out/"feedback"/f"{name}_session{session}.npz",attacked=current["x"].numpy(),labels=current["y"],official_train_indices=current["source"],
                original_clean_uint8=images[current["source"],None],clean_predictions=(train_z[current["source"]]>=0).astype(np.int64),attacked_predictions=(az[success]>=0).astype(np.int64),feedback_session=current["session"],original_split=np.array("official_train_fitting_T"),
                pool_indices=pool,pool_labels=fy,pool_clean_logits=train_z[pool],pool_attacked_logits=az,pool_success=success,pool_linf_255=anorm,epsilon_255=np.array(epsilon))
            self.feedbackrows.append({"model":name,"session":session,"epsilon_255":epsilon,"control_BASR":controlq,"control_eligible_normal":int((eligibility&(cy==0)).sum()),"control_eligible_pneumonia":int((eligibility&(cy==1)).sum()),
              "pool_n":512,"feedback_apgd_steps":feedback_steps,"successful_normal":int((success&(fy==0)).sum()),"successful_pneumonia":int((success&(fy==1)).sum()),"history_before":len(history["y"]),"max_linf_255":float(anorm.max()),
              "accepted_feedback":False,"new_feedback_count":int(success.sum()),"cumulative_coach_examples_after":len(history["y"]),"augmented_training_examples_after":len(T)+len(history["y"]),"unique_coach_source_ids_after":int(len(np.unique(history["source"])))})
            model_before=copy.deepcopy(model.state_dict());opt_before=copy.deepcopy(opt.state_dict())
            accepted_this=False
            # Preserve the professor's original two defender updates verbatim.
            # Optional cautious retries are NEW experimental intervention.
            update_schedule=[(1,40,1e-4),(2,20,5e-5)]
            if self.a.guard_aware_retries and session >= 2:
                update_schedule.extend([(3,10,2.5e-5),(4,5,1e-5)])
            for attempt,steps,lr in update_schedule:
                if total_attempts >= (20 if self.a.guard_aware_retries else 10):
                    break
                # EVERY retry starts from the SAME pre-session model and optimizer.
                # This avoids training on top of a rejected model.
                if attempt > 1:
                    model.load_state_dict(model_before)
                    opt.load_state_dict(opt_before)
                total_attempts+=1;tag=f"{name}_session{session}_attempt{attempt}"
                loss=self.gym_update(model,opt,ti,ty,current,history,steps,lr,42000+NAMES.index(name)*1000+session*10+attempt)
                m,_,_=self.clean_metrics(model,data,T,P,V,tag)
                rows,rmean,_=self.curve(model,vi,vy,VGRID,2000000,"validation",name,session,tag,baseline_vcorrect)
                tdrop=base["T"]["balanced_accuracy"]-m["T"]["balanced_accuracy"]
                vdrop=base["V"]["balanced_accuracy"]-m["V"]["balanced_accuracy"]
                passes=tdrop<=.01+1e-12 and vdrop<=.02+1e-12
                self.attempts.append({"model":name,"session":session,"attempt":attempt,"steps":steps,"lr":lr,"loss":loss,"T_BA":m["T"]["balanced_accuracy"],"V_BA":m["V"]["balanced_accuracy"],
                  "T_BA_drop_vs_baseline":tdrop,"V_BA_drop_vs_baseline":vdrop,"validation_mean_robust_BA":rmean,"guards_pass":passes,"control_epsilon_255":epsilon,
                  "training_examples":steps*64,"training_optimizer_steps":steps,
                  "experimental_guard_aware_retry":attempt>2,
                  "feedback_apgd_steps":feedback_steps})
                self.flush();print(name,"SESSION",session,"attempt",attempt,"eps",epsilon,"TBA",round(m['T']['balanced_accuracy'],4),"VBA",round(m['V']['balanced_accuracy'],4),"Rmean",round(rmean,4),"guards",passes,flush=True)
                if passes:
                    accepted+=1;accepted_this=True
                    torch.save({"name":name,"state_dict":model.state_dict(),"norm":norm,"session":accepted,"seed":42,"accepted_attempt":attempt,"clean_metrics":m,"Rmean":rmean},self.out/"checkpoints"/f"{name}_D{accepted}.pt")
                    for r in rows:r["tag"]=f"{name}_D{accepted}"
                    self.valcurves.extend(rows);self.save_session(name,accepted,m,rmean,epsilon,attempt)
                    for key in history:
                        history[key]=torch.cat([history[key],current[key]]) if key=="x" else np.concatenate([history[key],current[key]])
                    assert len(history["y"])<=2560 and np.array_equal(history["y"],yy[history["source"]])
                    self.feedbackrows[-1].update({"accepted_feedback":True,"cumulative_coach_examples_after":len(history["y"]),"augmented_training_examples_after":len(T)+len(history["y"]),"unique_coach_source_ids_after":int(len(np.unique(history["source"])))})
                    write_json(self.out/"feedback"/f"{name}_history_D{accepted}.json",{"official_train_indices":history['source'].tolist(),"feedback_session":history['session'].tolist(),"labels":history['y'].tolist(),"n":len(history['y']),"augmented_training_examples":len(T)+len(history['y']),"original_T_preserved":True,"all_accepted_coach_examples_retained":True})
                    torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"session":accepted},self.a.scratch/f"{name}_latest_optimizer.pt")
                    self.flush()
                    break
            if not accepted_this:
                model.load_state_dict(model_before)
                opt.load_state_dict(opt_before)
                reason="clean-performance guard failed all allowed defender-update attempts"
                break
        choices=[r for r in self.sessions if r["model"]==name]
        chosen=max(choices,key=lambda r:(r["validation_mean_robust_BA"],r["V_balanced_accuracy"],-r["session"]))
        write_json(self.out/f"{name}_selection.json",{"accepted_sessions":accepted,"attempts":total_attempts,"stop_reason":reason,"selected_session":chosen["session"],
                    "selection":"maximum mean full-validation robust balanced accuracy over0.5,1,2,4/255; ties clean validation BA, then earlier; D0 included","baseline_metrics":base})
        del model,history;torch.cuda.empty_cache();return accepted
    def final_test(self,name,count,data):
        x=torch.from_numpy(data["test"][0][:,None].astype(np.float32)/255);y=data["test"][1].astype(np.int64);baseline=None
        for session in range(count+1):
            cp=torch.load(self.out/"checkpoints"/f"{name}_D{session}.pt",map_location=self.device,weights_only=False)
            model=self.s.BinaryModel(name,**cp["norm"]).to(self.device);model.load_state_dict(cp["state_dict"])
            rows,rmean,correct=self.curve(model,x,y,TESTGRID,4000000,"test",name,session,f"{name}_D{session}",baseline)
            if baseline is None:baseline=correct
            self.testcurves.extend(rows);self.flush()
            print(name,"TEST D",session,"Rmean all nonzero",round(rmean,4),flush=True)
            del model;torch.cuda.empty_cache()

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--original-study",type=Path,required=True);ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--models",nargs="+",choices=NAMES,default=NAMES,
                    help="Model(s) to run; begin with --models compact_cnn")
    ap.add_argument("--apgd-steps",type=int,default=40,
                    help="APGD iterations for feedback, validation, test (controller uses 20-step attempts)")
    ap.add_argument("--max-sessions",type=int,default=5,help="Maximum accepted coaching sessions")
    ap.add_argument("--guard-aware-retries",action="store_true",
                    help="EXPERIMENTAL: if both original attempts fail at Session >=2, try 10 steps/2.5e-5 and 5 steps/1e-5; clean guards unchanged")
    ap.add_argument("--later-feedback-steps",type=int,default=40,
                    help="APGD feedback steps from Session 2 onward only. Keep at 40 to isolate gentler updates; 60 is a separate ablation.")
    ap.add_argument("--skip-final-test",action="store_true",
                    help="Pilot option: freeze results but do not read official test data")
    ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parent);ap.add_argument("--scratch",type=Path,required=True);args=ap.parse_args()
    if args.apgd_steps < 1:ap.error("--apgd-steps must be positive")
    if args.later_feedback_steps < 1:ap.error("--later-feedback-steps must be positive")
    if not 1 <= args.max_sessions <= 5:ap.error("--max-sessions must be between 1 and 5")
    if args.out.exists() and any(args.out.iterdir()):ap.error(f"Output folder must be new or empty: {args.out}")
    args.out.mkdir(parents=True,exist_ok=True);args.scratch.mkdir(parents=True,exist_ok=True)
    for d in ["checkpoints","clean_logits","validation_logits","control_logits","test_logits","feedback"]:(args.out/d).mkdir(exist_ok=True)
    spec=importlib.util.spec_from_file_location("original_study",args.original_study/"run_study.py");study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)
    torch.set_num_threads(4);study.seed_all(42);assert torch.cuda.is_available()
    data=study.load_data(args.data);T,P,C,V,norm,priorities=prep_split(data,args.out)
    protocol={"study":"executed single-seed Adversarial Gym pilot","models":args.models,"seed":42,"baseline_epochs":10,"baseline_optimizer":"AdamW lr1e-3 weight_decay1e-4 cosine; batch64; BCE pos_weight Tnegative/Tpositive; noaugmentation; VBA/AUROC checkpoint selection",
       "normalization":"fit T only","control_panel_n":256,"control_target_balanced_asr":.8,"control_min_class_asr":.75,"coarse_control_budgets_255":CONTROLGRID,"control_midpoints":3,"control_retry_policy":"class-aware selective APGD-CE with one extra 20-step attempt",
       "feedback":"Every new APGD-CE attack starts from the immutable original clean T[source_index], never a replay/attacked image.512 current clean-correct T examples chosen by fixed per-class random priorities; only actual flips qualify; y_feedback equals original ground-truth T label (automatic stand-in for human correction under the label-preserving bounded-perturbation assumption). No P/V/test example used for optimizer steps.",
       "gym_sessions_target":args.max_sessions,
       "max_update_attempts_per_model":20 if args.guard_aware_retries else 10,
       "guard_aware_retries":args.guard_aware_retries,
       "additional_update_attempts_session_2_onward": [[10,2.5e-5],[5,1e-5]] if args.guard_aware_retries else [],
       "feedback_apgd_steps_session1":args.apgd_steps,
       "feedback_apgd_steps_session2_onward":args.later_feedback_steps,
       "gym_optimizer":"AdamW weight_decay1e-4, original 40 steps/1e-4 initial and 20 steps/5e-5 rollback retry; optional cautious retries",
       "gym_batch":"64:32clean+16current+16history; each component classbalanced, replacement sampling; emptyhistory changes current to32; unweighted BCE",
       "history":"Original fitting T plus ALL successful feedback from accepted sessions; no original T image or accepted coach example removed. At most5*512=2560 coach examples, sampled class-balanced. Repeated source indices from different sessions allowed. Rejected feedback is not appended; retry reuses same current examples and appends once if accepted.",
       "guard":"baseline fitting-T BA drop<=0.01 AND clean validation BA drop<=0.02; original clean baselines fixed across sessions",
       "retry":"Every rejected attempt is rolled back to pre-session model and optimizer; original retry 20steps/5e-5; optional Session >=2 additional retries 10steps/2.5e-5 and 5steps/1e-5; seed42000+1000*modelindex+10*session+attempt; guards unmodified",
       "validation_attack_grid_255":VGRID,"selection":"max mean full-validation robust BA over nonzero Vgrid, ties clean VBA then earlier, includes D0",
       "test_attack_grid_255":TESTGRID,"test_policy":"Both model trajectories and selected checkpoints fixed before final test curves; no test feedback or selection",
       "attack":"APGD-CE, fresh independent APGD for feedback and fixed --apgd-steps for validation/test; class-aware 20-step plus selective 20-step restarts for control; no cross-epsilon warm starts",
       "attack_precision":"float32; raw[0,1] clipping and Linf projection; fixed clean eligibility per control session",
        "attack_compute_accounting":"steps multiplied by images is a proxy, not exact APGD gradient count",
       "guards_do_not_guarantee":"P or test accuracy preservation, robustness certification, patient-level independence or generalization across training seeds",
       "experimental_variant_warning":"New defender update schedule is a distinct experimental ablation and must not be described as unchanged professor Gym. No guarantee of two accepted sessions.",
       "versions":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,"gpu":torch.cuda.get_device_name(0)},
       "input_hashes":{"dataset_sha256":hashlib.sha256(args.data.read_bytes()).hexdigest(),"original_model_and_pgd_script_sha256":hashlib.sha256((args.original_study/"run_study.py").read_bytes()).hexdigest(),"gym_script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
    write_json(args.out/"protocol.json",protocol)
    runner=Runner(args,study);counts={}
    for name in args.models:counts[name]=runner.run_model(name,data,T,P,C,V,norm,priorities)
    write_json(args.out/"trajectories_frozen_before_test.json",{"accepted_sessions":counts,"model_selections":{n:json.loads((args.out/f"{n}_selection.json").read_text()) for n in args.models}})
    if not args.skip_final_test:
        for name in args.models:runner.final_test(name,counts[name],data)
    runner.flush();write_json(args.out/"COMPLETE.json",{"status":"pilot_complete" if args.skip_final_test else "complete","accepted_sessions":counts,"seconds":time.perf_counter()-runner.start})

if __name__=="__main__":main()
