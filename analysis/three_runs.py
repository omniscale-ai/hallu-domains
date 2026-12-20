"""Three runs on the evaluation subset (Sections 4.3, 5.1, 5.3 and 5.5, Figure 4).

Run 1 of every configuration is the registered run (final_benchmark_main.BIGPILOT_RUNS); runs 2 and 3
are listed below. Prints, per GPT-6 Luna construction, the construction-minus-plain difference in
two-label balanced accuracy per run with its 95% interval, their mean and SD (Figure 4's GPT-6 Luna
bands), and for the three plain detectors the balanced accuracy, unanswered statements, domain gap,
full-paper flags, and the Opus-Sonnet and Luna-Sonnet differences per run.

Claude runs 2-3 go through Claude Code: Sonnet 5.5 run 2 with 2.1.223, the rest with 2.1.353
(run 1: 2.1.286); the version is in each manifest's cli_auth.

    python -m analysis.three_runs [resamples]
"""
import statistics as st, json, sys
import numpy as np
import analysis.final_benchmark_main as FM
import analysis.final_benchmark_stats as FS
from analysis.source_level_gap import RUNS, NB, verdicts, side, two_label_ba
from src import final_benchmark as FB
from src import post_stratified_bootstrap as SB
R1 = FM.BIGPILOT_RUNS
LUNA_NEW = {
 "plain": [("20261219T222610Z_condAN_effort_high","20261219T222635Z_condAN_effort_high"),("20261219T230106Z_condAN_effort_high","20261219T230155Z_condAN_effort_high")],
 "wrapper": [("20261219T222716Z_condRC_effort_high","20261219T222752Z_condRC_effort_high"),("20261219T230253Z_condRC_effort_high","20261219T230608Z_condRC_effort_high")],
 "wrapper_claim_fix": [("20261219T222846Z_condRC_effort_high","20261219T222924Z_condRC_effort_high"),("20261219T230741Z_condRC_effort_high","20261219T230855Z_condRC_effort_high")],
 "rationale": [("20261219T223020Z_condARN_effort_xhigh","20261219T223231Z_condARN_effort_xhigh"),("20261219T231023Z_condARN_effort_xhigh","20261219T231424Z_condARN_effort_xhigh")],
 "critic": [("20261219T223434Z_condACN_effort_xhigh","20261219T223504Z_condACN_effort_xhigh"),("20261219T231830Z_condACN_effort_xhigh","20261219T231932Z_condACN_effort_xhigh")],
 "summary_graph_doc": [("20261219T223555Z_condSGD_effort_high","20261219T223722Z_condSGD_effort_high"),("20261219T232051Z_condSGD_effort_high","20261219T232331Z_condSGD_effort_high")],
 "briefs": [("20261219T225853Z_condBRN_effort_xhigh","20261219T225954Z_condBRN_effort_xhigh"),("20261219T234043Z_condBRN_effort_xhigh","20261219T234142Z_condBRN_effort_xhigh")],
}
def load_luna(cfg, k):
    key=f"luna:{cfg}"
    if k==0: return FM._load(key, R1)
    spec={"run_ids": LUNA_NEW[cfg][k-1]}
    if cfg=="summary_graph_doc": spec.update({"predictions_dir":"results/summary_graph","no_manifest":True})
    return FM._load(key, {key: spec})
RUNS3 = {
 "opus55": [None, ("20261220T113235Z_condAN_effort_high","20261220T114446Z_condAN_effort_high"), ("20261220T120801Z_condAN_effort_high","20261220T122221Z_condAN_effort_high")],
 "sonnet55": [None, ("20261219T234319Z_condAN_effort_high","20261219T234751Z_condAN_effort_high"), ("20261220T115117Z_condAN_effort_high","20261220T120234Z_condAN_effort_high")],
 "luna": [None, ("20261219T222610Z_condAN_effort_high","20261219T222635Z_condAN_effort_high"), ("20261219T230106Z_condAN_effort_high","20261219T230155Z_condAN_effort_high")]}
ids1={"opus55":RUNS["Claude Opus 5.5"],"sonnet55":RUNS["Claude Sonnet 5.5"],"luna":RUNS["GPT-6 Luna"]}
def load(m,k):
    if k==0: return FM._load(f"{m}:plain", FM.BIGPILOT_RUNS)
    return FM._load(f"{m}:plain", {f"{m}:plain":{"run_ids":RUNS3[m][k]}})

def main():
    res = int(sys.argv[1]) if len(sys.argv)>1 else 2000
    print('== GPT-6 Luna constructions')
    plain=[load_luna("plain",k) for k in range(3)]
    pb=[FS.paired_delta(plain[0],plain[k],version="complete",grading="two_class",resamples=200) for k in range(3)]
    print("plain BA per run:", [round(d["point_b"],3) for d in pb])
    out={}
    for cfg in ["rationale","critic","wrapper","wrapper_claim_fix","briefs","summary_graph_doc"]:
        runs=[load_luna(cfg,k) for k in range(3)]
        ds=[FS.paired_delta(plain[k],runs[k],version="complete",grading="two_class",resamples=res) for k in range(3)]
        bas=[d["point_b"] for d in ds]; dif=[d["delta"] for d in ds]
        print(f"{cfg:18s} BA {[round(x,3) for x in bas]} sd {st.stdev(bas):.4f} | diff {[round(x,3) for x in dif]} mean {st.mean(dif):+.3f} sd {st.stdev(dif):.4f} | run CIs {[(round(d['lo'],3),round(d['hi'],3)) for d in ds]}")
        out[cfg]=dict(ba=bas,diff=dif,ci=[(d['lo'],d['hi']) for d in ds],n=[d['n'] for d in ds])
    pbas=[d["point_b"] for d in pb]; print(f"plain sd {st.stdev(pbas):.4f}")

    print('== plain detectors')
    P={m:[load(m,k) for k in range(3)] for m in RUNS3}
    three=FB.three_class_ids(); sub={}
    for h in ("scientific","general"):
        rows=[json.loads(l) for l in open(f"items/items_final_bigpilot_{h}.jsonl") if l.strip()]
        sub[h]=SB.attach_documents([r for r in rows if r["item_id"] in three and r["gold_3class"] is not None])
    papers=[r for r in sub["scientific"] if r["strata"]["arm_source"] in ("msumbench_medical","covidqa")]
    uns=[r for r in papers if r["gold_3class"]!="supported"]
    for m in RUNS3:
        bas=[];gaps=[];flags=[];miss=[]
        for k in range(3):
            d=FS.paired_delta(P[m][0],P[m][k],version="complete",grading="two_class",resamples=100)
            bas.append(d["point_b"]); miss.append(d["missing"]["b"])
            pred=verdicts(ids1[m] if k==0 else RUNS3[m][k]); one=np.ones(3*NB)
            a=two_label_ba(side(sub["scientific"],pred).sum(0),one); b=two_label_ba(side(sub["general"],pred).sum(0),one); gaps.append(float(a-b))
            flags.append(sum(pred.get(r["item_id"]) not in (None,0) for r in uns))
        print(f"{m:9s} BA {[round(x,3) for x in bas]} mean {st.mean(bas):.3f} sd {st.stdev(bas):.4f} | unanswered {miss} | gap {[round(x,3) for x in gaps]} mean {st.mean(gaps):+.3f} sd {st.stdev(gaps):.4f} | full-paper flags of 20 {flags}")
    for a,b in (("sonnet55","opus55"),("sonnet55","luna")):
        ds=[FS.paired_delta(P[a][k],P[b][k],version="complete",grading="two_class",resamples=res) for k in range(3)]
        print(f"{b} - {a}: {[round(d['delta'],3) for d in ds]} mean {st.mean(d['delta'] for d in ds):+.3f} sd {st.stdev(d['delta'] for d in ds):.4f} CIs {[(round(d['lo'],3),round(d['hi'],3)) for d in ds]}")


if __name__ == '__main__':
    main()
