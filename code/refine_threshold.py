"""Retrospective refinement of an observed 80% balanced attack-success crossing.

This adaptively queries previously evaluated TEST data. It is not Gym training,
held-out controller evaluation, a statistical threshold estimate, or a proof of
minimum attack strength. It never writes into the original study directory.
"""
from pathlib import Path
import argparse, csv, hashlib, importlib.util, json, platform, sys, time
sys.dont_write_bytecode=True
import numpy as np
import torch

def json_out(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
def csv_out(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--study-dir",type=Path,required=True)
    ap.add_argument("--source-script",type=Path,default=Path(__file__).resolve().parents[2]/"EVOLEARN-Explaining-Adversarial-Attacks/code/run_study.py")
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument("--batch-size",type=int,default=32)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    source=args.source_script
    spec=importlib.util.spec_from_file_location("original_study",source)
    study=importlib.util.module_from_spec(spec); spec.loader.exec_module(study)
    torch.set_num_threads(4); study.seed_all(42); device="cuda"
    assert torch.cuda.is_available()
    data=study.load_data(args.data)
    images,y=data["test"]; y=y.astype(np.int64)
    x=torch.from_numpy(images[:,None].astype(np.float32)/255)
    yt=torch.from_numpy(y.astype(np.float32)).to(device)
    prior=json.loads((args.study_dir/"results.json").read_text())
    with (args.study_dir/"per_image_results.csv").open() as f: prior_rows=list(csv.DictReader(f))
    clean={}
    for name in study.MODELS:
        model,_=study.load_model(name,args.study_dir,device)
        z,yy=study.evaluate(model,study.loader(data["test"],64),device)
        assert np.array_equal(yy,y)
        originals=sorted([r for r in prior_rows if r["model"]==name and float(r["epsilon_255"])==0],key=lambda r:int(r["test_index"]))
        oldz=np.array([float(r["clean_logit_pneumonia"]) for r in originals])
        assert np.max(np.abs(z-oldz))<1e-5
        clean[name]=z; del model; torch.cuda.empty_cache()
    common=np.ones(len(y),dtype=bool)
    for z in clean.values(): common &= (z>=0)==y
    assert common.sum()==534 and np.bincount(y[common]).tolist()==[149,385]
    original_common=np.array([r["common_clean_correct"]=="True" for r in originals])
    assert np.array_equal(common,original_common)
    common_counts=np.bincount(y[common],minlength=2)
    protocol={"interpretation":"Retrospective adaptive test-sweep illustration only; not training-control feedback, held-out Gym evaluation or certified minimum.",
      "target_common_balanced_asr":.8,"fixed_common_cohort_n":int(common.sum()),"common_class_counts":common_counts.tolist(),
      "common_official_test_indices":np.flatnonzero(common).tolist(),"all_test_n":624,
      "reproduced_epsilon_255":[0,.5,1,2],"adaptive_midpoint_queries_per_model":5,
      "search_initial_interval_255":[1,2],"final_search_resolution_255":1/32,
      "method":"PGD20, zero plus uniform-random start, alpha=epsilon/4, frozen models, best negative true-class margin over all iterates and feasible smaller-budget archive candidates.",
      "reproduction_seed":"42 + original budget index * 10000 + batch start index; original indexes:0->0,0.5->1,1->2,2->3",
      "refinement_seed":"42 + 100000 + midpoint-query number(1..5) * 10000 + batch start index; same convention for both models",
      "archive":"Whenever a later smaller-budget candidate increases an earlier larger-budget image's incorrect-class margin, retain it at the larger budget too. No extra gradient calls; propagation is logged.",
      "decision_threshold":"pneumonia if raw logit >=0","dtype":"float32; TF32 disabled; deterministic cuDNN; no mixed precision",
      "batch_size":args.batch_size,"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,"gpu":torch.cuda.get_device_name(0),
      "input_sha256":{"dataset":hashlib.sha256(args.data.read_bytes()).hexdigest(),"original_study_script":hashlib.sha256(source.read_bytes()).hexdigest(),**{n:hashlib.sha256((args.study_dir/f"{n}.pt").read_bytes()).hexdigest() for n in study.MODELS}}}
    json_out(args.out/"protocol.json",protocol)
    all_query_rows=[]; all_image_rows=[]; summaries=[]; all_updates=[]
    for name in study.MODELS:
        start=time.perf_counter(); model,_=study.load_model(name,args.study_dir,device)
        clean_z=clean[name]; correct=((clean_z>=0)==y); signed=2*y-1
        archive={}; query_rows=[]; reproduction=[]
        def metrics(z):
            success=((z>=0)!=y)&correct
            count=[int(success[common&(y==c)].sum()) for c in [0,1]]
            q=float(np.mean(np.array(count)/common_counts))
            return {"common_balanced_asr":q,"common_asr":float(success[common].mean()),
              "common_success_normal_count":count[0],"common_success_pneumonia_count":count[1],
              "common_normal_asr":count[0]/int(common_counts[0]),"common_pneumonia_asr":count[1]/int(common_counts[1]),
              "own_balanced_asr":float(np.mean([success[correct&(y==c)].mean() for c in [0,1]])),
              "own_asr":float(success[correct].mean()),"all_test_accuracy_after_attack":float(((z>=0)==y).mean())}
        def query(budget,phase,number,seed_base):
            t=time.perf_counter(); lower=sorted(b for b in archive if b<budget)
            previous=archive[lower[-1]]["adv"] if lower else None
            advs=[]; zs=[]
            for lo in range(0,len(y),args.batch_size):
                hi=min(lo+args.batch_size,len(y))
                if budget==0:
                    adv=x[lo:hi]; z=torch.from_numpy(clean_z[lo:hi])
                else:
                    adv,z=study.pgd(model,x[lo:hi].to(device),yt[lo:hi],budget/255,20,seed_base+lo,
                         previous=previous[lo:hi].to(device) if previous is not None else None)
                    adv=adv.cpu(); z=z.cpu()
                advs.append(adv); zs.append(z)
            adv=torch.cat(advs); z=torch.cat(zs).numpy(); delta=(adv-x).abs()
            linf=delta.flatten(1).max(dim=1).values.numpy()*255
            assert linf.max()<=budget+2e-5 and float(adv.min())>=0 and float(adv.max())<=1
            m=metrics(z)
            row={"model":name,"phase":phase,"query_number":number,"epsilon_255":budget,"seed_base":seed_base,
              "initial_archive_lower_budget_255":lower[-1] if lower else "",**m,
              "max_linf_255":float(linf.max()),"mean_linf_255":float(linf.mean()),
              "seconds":time.perf_counter()-t,"gradient_image_evaluations":0 if budget==0 else len(y)*40,
              "gradient_batch_calls":0 if budget==0 else int(np.ceil(len(y)/args.batch_size))*40,
              "passed_80_percent_at_query":m["common_balanced_asr"]>=.8}
            query_rows.append(row)
            archive[budget]={"adv":adv,"z":z.copy(),"original_z":z.copy(),"original_linf":linf.copy(),"metrics":m}
            for higher in sorted(b for b in archive if b>budget):
                old=archive[higher]; improved=(-signed*z)> (-signed*old["z"])
                oldq=old["metrics"]["common_balanced_asr"]
                if improved.any():
                    old["adv"][improved]=adv[improved]; old["z"][improved]=z[improved]
                    old["metrics"]=metrics(old["z"])
                all_updates.append({"model":name,"new_budget_255":budget,"updated_higher_budget_255":higher,
                  "improved_image_count":int(improved.sum()),"old_common_balanced_asr":oldq,"new_common_balanced_asr":old["metrics"]["common_balanced_asr"]})
            if phase=="reproduction":
                p=next(r for r in prior["fronts"] if r["model"]==name and r["epsilon_255"]==budget)
                expected=sorted([r for r in prior_rows if r["model"]==name and float(r["epsilon_255"])==budget],key=lambda r:int(r["test_index"]))
                oldz=np.array([float(r["attacked_logit_pneumonia"]) for r in expected])
                err=float(np.max(np.abs(z-oldz)))
                assert abs(m["common_balanced_asr"]-p["common_balanced_asr"])<1e-12
                assert np.array_equal(z>=0,oldz>=0)
                assert err<1e-4
                reproduction.append({"epsilon_255":budget,"common_balanced_asr":m["common_balanced_asr"],"original_common_balanced_asr":p["common_balanced_asr"],"max_attacked_logit_error":err,"predictions_equal":True})
            print(name,phase,number,"eps255",budget,"common BASR",round(m["common_balanced_asr"],6),"seconds",round(time.perf_counter()-start,1),flush=True)
        for i,b in enumerate([0.,.5,1.,2.]): query(b,"reproduction",i,42+i*10000)
        assert archive[1.]["metrics"]["common_balanced_asr"]<.8<=archive[2.]["metrics"]["common_balanced_asr"]
        for i in range(1,6):
            upper=min(b for b in archive if archive[b]["metrics"]["common_balanced_asr"]>=.8)
            lower=max(b for b in archive if b<upper and archive[b]["metrics"]["common_balanced_asr"]<.8)
            query((lower+upper)/2,"midpoint",i,42+100000+i*10000)
        upper=min(b for b in archive if archive[b]["metrics"]["common_balanced_asr"]>=.8)
        lower=max(b for b in archive if b<upper and archive[b]["metrics"]["common_balanced_asr"]<.8)
        assert abs((upper-lower)-1/32)<1e-12
        ordered=sorted(archive)
        for i,b in enumerate(ordered):
            if i:
                assert np.all(-(2*y-1)*archive[b]["z"] >= -(2*y-1)*archive[ordered[i-1]]["z"]-1e-6)
            found=next(r for r in query_rows if r["epsilon_255"]==b)
            found.update({"final_archive_"+k:v for k,v in archive[b]["metrics"].items()})
            for j in range(len(y)):
                all_image_rows.append({"model":name,"epsilon_255":b,"test_index":j,"true_class":int(y[j]),"common_clean_correct":bool(common[j]),"own_clean_correct":bool(correct[j]),"clean_logit":float(clean_z[j]),"query_logit":float(archive[b]["original_z"][j]),"final_archive_logit":float(archive[b]["z"][j]),"query_linf_255":float(archive[b]["original_linf"][j]),"final_archive_linf_255":float((archive[b]["adv"][j]-x[j]).abs().max())*255})
        summary={"model":name,"target":.8,"lowest_observed_passing_epsilon_255":upper,
          "passing_common_balanced_asr":archive[upper]["metrics"]["common_balanced_asr"],
          "passing_common_normal_asr":archive[upper]["metrics"]["common_normal_asr"],
          "passing_common_pneumonia_asr":archive[upper]["metrics"]["common_pneumonia_asr"],
          "passing_success_normal_count":archive[upper]["metrics"]["common_success_normal_count"],
          "passing_success_pneumonia_count":archive[upper]["metrics"]["common_success_pneumonia_count"],
          "nearest_observed_nonpassing_epsilon_255":lower,"nonpassing_common_balanced_asr":archive[lower]["metrics"]["common_balanced_asr"],
          "observed_bracket_width_255":upper-lower,"gradient_image_evaluations_reproduction":len(y)*40*3,
          "gradient_image_evaluations_refinement":len(y)*40*5,"seconds":time.perf_counter()-start,
          "scope":"Smallest passing budget among sampled PGD policies; nonpassing query is not a certified lower bound."}
        summaries.append(summary); all_query_rows.extend(query_rows)
        np.savez_compressed(args.out/f"{name}_selected_tensors.npz",clean=x.numpy(),attacked=archive[upper]["adv"].numpy(),
            labels=y,common_clean_correct=common,own_clean_correct=correct,clean_logits=clean_z,
            attacked_logits=archive[upper]["z"],epsilon_255=np.array(upper),official_test_indices=np.arange(len(y)))
        json_out(args.out/f"{name}_reproduction.json",reproduction)
        json_out(args.out/f"{name}_summary.json",summary)
        csv_out(args.out/f"{name}_queries.csv",query_rows)
        print("COMPLETE",name,json.dumps(summary),flush=True)
        del model,archive; torch.cuda.empty_cache()
    csv_out(args.out/"query_metrics.csv",all_query_rows)
    csv_out(args.out/"per_query_image_results.csv",all_image_rows)
    csv_out(args.out/"threshold_summary.csv",summaries)
    json_out(args.out/"threshold_summary.json",summaries)
    json_out(args.out/"archive_updates.json",all_updates)
    json_out(args.out/"costs.json",{"reproduction_gradient_image_evaluations":2*3*624*40,
      "new_refinement_gradient_image_evaluations":2*5*624*40,"total_gradient_image_evaluations":2*8*624*40,
      "total_gradient_batch_calls":2*8*40*int(np.ceil(624/args.batch_size)),"note":"No additional gradient evaluations for retaining or propagating archive candidates; no training occurred."})

if __name__=="__main__": main()
