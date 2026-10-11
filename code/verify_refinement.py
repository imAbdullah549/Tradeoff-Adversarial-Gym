"""Recompute summary metrics from saved query rows and validate selected tensors."""
from pathlib import Path
import argparse, csv, importlib.util, json, sys
sys.dont_write_bytecode=True
import numpy as np

ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--study-dir",type=Path)
ap.add_argument("--out",type=Path,required=True)
ap.add_argument("--source-script",type=Path,default=Path(__file__).resolve().parents[2]/"EVOLEARN-Explaining-Adversarial-Attacks/code/run_study.py")
args=ap.parse_args(); out=args.out
with (out/"per_query_image_results.csv").open() as f: rows=list(csv.DictReader(f))
with (out/"query_metrics.csv").open() as f: queries=list(csv.DictReader(f))
summary=json.loads((out/"threshold_summary.json").read_text())
assert len(rows)==2*9*624 and len(queries)==18
max_norm=0.; checked=0
tensor_forward_checks=[]
for name in ["compact_cnn","resnet18"]:
    prev_margin=None
    for q in sorted([q for q in queries if q["model"]==name],key=lambda q:float(q["epsilon_255"])):
        b=float(q["epsilon_255"])
        r=sorted([r for r in rows if r["model"]==name and float(r["epsilon_255"])==b],key=lambda r:int(r["test_index"]))
        assert [int(a["test_index"]) for a in r]==list(range(624))
        y=np.array([int(a["true_class"]) for a in r]); c=np.array([a["common_clean_correct"]=="True" for a in r])
        assert np.bincount(y[c]).tolist()==[149,385]
        for key,prefix in [("query_logit",""),("final_archive_logit","final_archive_")]:
            z=np.array([float(a[key]) for a in r]); success=(z>=0)!=y
            counts=np.array([int(success[c&(y==k)].sum()) for k in [0,1]])
            basr=float((counts/np.array([149,385])).mean())
            assert abs(basr-float(q[prefix+"common_balanced_asr"]))<1e-12
        current_margin=-(2*y-1)*z
        if prev_margin is not None: assert np.all(current_margin>=prev_margin-1e-6)
        prev_margin=current_margin
        norms=np.array([float(a["final_archive_linf_255"]) for a in r])
        assert norms.max()<=b+2e-5
        max_norm=max(max_norm,float(norms.max()-b)); checked+=1
    s=next(s for s in summary if s["model"]==name)
    model_queries=[q for q in queries if q["model"]==name]
    passing=[q for q in model_queries if float(q["final_archive_common_balanced_asr"])>=.8]
    upper=min(float(q["epsilon_255"]) for q in passing)
    lower=max(float(q["epsilon_255"]) for q in model_queries if float(q["epsilon_255"])<upper and float(q["final_archive_common_balanced_asr"])<.8)
    upper_query=next(q for q in model_queries if float(q["epsilon_255"])==upper)
    lower_query=next(q for q in model_queries if float(q["epsilon_255"])==lower)
    assert upper==s["lowest_observed_passing_epsilon_255"] and lower==s["nearest_observed_nonpassing_epsilon_255"]
    assert float(upper_query["final_archive_common_balanced_asr"])==s["passing_common_balanced_asr"]
    assert float(lower_query["final_archive_common_balanced_asr"])==s["nonpassing_common_balanced_asr"]
    for class_name in ["normal","pneumonia"]:
        assert int(upper_query[f"final_archive_common_success_{class_name}_count"])==s[f"passing_success_{class_name}_count"]
        assert float(upper_query[f"final_archive_common_{class_name}_asr"])==s[f"passing_common_{class_name}_asr"]
    assert s["passing_common_balanced_asr"]>=.8>s["nonpassing_common_balanced_asr"]
    assert s["lowest_observed_passing_epsilon_255"]-s["nearest_observed_nonpassing_epsilon_255"]==1/32
    with np.load(out/f"{name}_selected_tensors.npz") as arrays:
        d={key:arrays[key] for key in arrays.files}
    assert d["clean"].shape==d["attacked"].shape==(624,1,128,128)
    assert d["epsilon_255"]==s["lowest_observed_passing_epsilon_255"]
    assert d["attacked"].min()>=0 and d["attacked"].max()<=1
    assert np.max(np.abs(d["attacked"]-d["clean"]))*255<=float(d["epsilon_255"])+2e-5
    selected_rows=sorted([r for r in rows if r["model"]==name and float(r["epsilon_255"])==upper],key=lambda r:int(r["test_index"]))
    assert np.array_equal(d["official_test_indices"],np.array([int(r["test_index"]) for r in selected_rows]))
    assert np.array_equal(d["labels"],np.array([int(r["true_class"]) for r in selected_rows]))
    assert np.array_equal(d["common_clean_correct"],np.array([r["common_clean_correct"]=="True" for r in selected_rows]))
    assert np.array_equal(d["own_clean_correct"],np.array([r["own_clean_correct"]=="True" for r in selected_rows]))
    assert np.array_equal(d["clean_logits"],np.array([float(r["clean_logit"]) for r in selected_rows]))
    assert np.array_equal(d["attacked_logits"],np.array([float(r["final_archive_logit"]) for r in selected_rows]))
    saved_norm=np.array([float(r["final_archive_linf_255"]) for r in selected_rows])
    tensor_norm=np.max(np.abs(d["attacked"]-d["clean"]),axis=(1,2,3)).astype(np.float64)*255
    assert np.array_equal(tensor_norm,saved_norm)
    success=(d["attacked_logits"]>=0)!=d["labels"]
    q=float(np.mean([success[d["common_clean_correct"]&(d["labels"]==k)].mean() for k in [0,1]]))
    assert abs(q-s["passing_common_balanced_asr"])<1e-12
    for rep in json.loads((out/f"{name}_reproduction.json").read_text()):
        assert rep["predictions_equal"] and rep["max_attacked_logit_error"]<1e-4
        assert rep["common_balanced_asr"]==rep["original_common_balanced_asr"]
    if args.study_dir:
        import torch
        torch.set_num_threads(4)
        spec=importlib.util.spec_from_file_location("original_study",args.source_script)
        study=importlib.util.module_from_spec(spec); spec.loader.exec_module(study)
        model,_=study.load_model(name,args.study_dir,"cpu")
        with torch.inference_mode():
            recomputed=np.concatenate([model(torch.from_numpy(d["attacked"][lo:lo+32])).numpy() for lo in range(0,624,32)])
        err=float(np.max(np.abs(recomputed-d["attacked_logits"])))
        assert err<1e-4 and np.array_equal(recomputed>=0,d["attacked_logits"]>=0)
        tensor_forward_checks.append({"model":name,"device":"cpu","max_attacked_logit_error":err,"all_selected_predictions_equal":True})
report={"status":"passed","per_image_query_rows":len(rows),"model_budget_queries":checked,
 "max_float32_linf_excess_in_255_units":max_norm,
 "selected_tensor_forward_checks":tensor_forward_checks,
 "checks":["complete unique test IDs","fixed common cohort class counts","query and final archive balanced ASR from raw logits","archive margin monotonicity","raw norm feasibility","selected tensor shapes/ranges/norms/ASR","smallest passing sampled budget derived independently from query metrics","NPZ rows and logits matched to selected CSV rows","observed 80% crossing at1/32 budget spacing","prior grid prediction and BASR reproduction"]}
(out/"verification.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
