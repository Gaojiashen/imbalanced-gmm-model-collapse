"""Class-wise value of synthetic data: resume-safe experiment and analysis driver.

Old checkpoints are read, never rewritten, if their training recipe and inputs
exactly match. New outputs are in outputs/rare_class_study; the paper is untouched.
Run: .venv/Scripts/python.exe -B code/run_rare_study.py --phase all
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

import gmm_experiment_common as core
from rare_metrics import RegionEvaluator

GROUPS = ("overall", "rare", "common")
METRICS = ("density_error", "density_overlap", "mass_error", "covered", "mass")
SYNTHETIC_SIZES = (200, 800, 1800, 3800)
LAMBDAS = (1., .8, .95, .9, .6, .5)


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    core.write_json(temp, obj)
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generations(args):
    return sorted({1, args.generations, *[i for i in (2, 5, 10) if i<=args.generations],
                   *range(args.eval_every, args.generations+1, args.eval_every)})


def recipe_name(mode, ns, lam):
    return f"{mode}/lambda_{lam:g}/ns_{ns}"


def legacy_paths(args, mode, ns, lam):
    """Only reuse exact recipe, reference-independent training and first model."""
    if args.no_reuse or args.n_real != 200:
        return None
    if mode == "fresh" and ns > 0:
        path = core.ROOT/"outputs/effective_sample_size"/f"lambda_{lam:g}"/f"ns_{ns}"
        expected = {"mode": "fresh", "n_fresh": 200, "n_synthetic": ns, "lambda": lam}
    elif mode == "synthetic" and ns == 2000:
        path = core.ROOT/"outputs/sampling_bias"/f"lambda_{lam:g}"
        expected = {"mode": "fresh", "n_fresh": 0, "n_synthetic": 2000, "lambda": lam}
    else:
        return None
    s = path/"settings/experiment.json"
    if not s.exists():
        return None
    old = core.read_json(s)
    if old.get("recipe") != expected or old.get("fit") != core.FIT or old.get("device") != args.device:
        return None
    if old.get("input_sha256", {}).get(core.FIRST_MODEL.name) != digest(core.FIRST_MODEL):
        return None
    if old.get("input_sha256", {}).get(core.TRUE_CONFIG.name) != digest(core.TRUE_CONFIG):
        return None
    return path


def fit_for_device(args):
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.set_num_threads(1)
        return core.fit_cuda
    return core.fit_cpu


def evaluate_checkpoint(evaluator, target, saved, generation, source):
    if target.exists():
        return core.read_json(target)
    result = evaluator.evaluate(core.parameters(saved))
    data = {"generation": generation, "source": str(source), **result}
    atomic_json(target, data)
    return data


def get_training_data(mode, ns, lam, seed, gen, previous, evaluator, args, fixed):
    if mode == "synthetic":
        return core.sample(previous, core.random_stream(seed, gen, 0), ns, lam)[0]
    if mode == "fixed":
        real = fixed
    else:
        real = core.sample(evaluator.true, core.random_stream(seed, gen, 3), args.n_real)[0]
    if not ns:
        return real
    synthetic = core.sample(previous, core.random_stream(seed, gen, 0), ns, lam)[0]
    return np.vstack((real, synthetic))


def run_seed(args, evaluator, fitter, mode, ns, lam, seed, allow_train):
    case = args.output/recipe_name(mode, ns, lam)
    directory = case/f"seed_{seed}"
    evaldir = directory/"metrics"
    modeldir = directory/"models"
    wanted = generations(args)
    legacy = legacy_paths(args, mode, ns, lam)
    legacy_models = legacy/f"seed_{seed}/models" if legacy else None
    legacy_matches = legacy_models and all(
        (legacy_models/f"generation_{g:04d}.json").exists() for g in wanted)
    if legacy_matches:
        origin = "reused"
        results = []
        for gen in wanted:
            path = legacy_models/f"generation_{gen:04d}.json"
            results.append(evaluate_checkpoint(evaluator, evaldir/f"generation_{gen:04d}.json",
                                               core.read_json(path), gen, path))
        print(f"{mode} lambda={lam:g} ns={ns} seed={seed}: reused {len(results)} fitted checkpoints", flush=True)
        return results, origin
    if not allow_train:
        return None, None
    modeldir.mkdir(parents=True, exist_ok=True)
    fixed = core.sample(evaluator.true, core.random_stream(seed, 2, 3), args.n_real)[0] if mode=="fixed" else None
    if fixed is not None and not (directory/"fixed_pool.npy").exists():
        np.save(directory/"fixed_pool.npy", fixed)
    first = core.read_json(core.FIRST_MODEL)
    local_models = sorted(modeldir.glob("generation_*.json"))
    if local_models:
        saved = core.read_json(local_models[-1])
        start = saved["generation"]
        previous = core.parameters(saved)
        # Re-create a metrics file if interrupted after the model was written.
        for path in local_models:
            gen = int(path.stem.split("_")[-1])
            target = evaldir/f"generation_{gen:04d}.json"
            if not target.exists():
                evaluate_checkpoint(evaluator, target, core.read_json(path), gen, path)
    else:
        start, previous = 1, core.parameters(first)
        payload = {**{k: v.tolist() for k,v in previous.items()}, "generation":1, "training":first.get("training")}
        path = modeldir/"generation_0001.json"
        atomic_json(path, payload)
        evaluate_checkpoint(evaluator, evaldir/"generation_0001.json", payload, 1, path)
    # Without synthetic data, each generation is independent of predecessor;
    # skipping non-evaluation generations yields the exact evaluated trajectory.
    run_gens = [g for g in wanted if g>start] if not ns else range(start+1, args.generations+1)
    started = time.perf_counter()
    for gen in run_gens:
        x = get_training_data(mode, ns, lam, seed, gen, previous, evaluator, args, fixed)
        fit_seed = int(core.random_stream(seed, gen, 1).integers(0, 2**32))
        previous, training = fitter(x, fit_seed, args)
        if not all(np.isfinite(v).all() for v in previous.values()):
            raise FloatingPointError("Nonfinite fitted parameters")
        if gen in wanted:
            payload = {**{k:v.tolist() for k,v in previous.items()}, "generation":gen, "training":training}
            path = modeldir/f"generation_{gen:04d}.json"
            atomic_json(path, payload)
            report = evaluate_checkpoint(evaluator, evaldir/f"generation_{gen:04d}.json", payload, gen, path)
            if gen in {2, 5, 10, args.generations} or gen%100==0:
                print(f"{mode} lambda={lam:g} ns={ns} seed={seed} gen={gen} rare_D={report['groups']['rare']['density_error']:.5f} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    return [core.read_json(evaldir/f"generation_{g:04d}.json") for g in wanted], "new"


def calibration(args, evaluator, fitter):
    old = core.ROOT/"outputs/effective_sample_size/calibration"
    target = args.output/"calibration"
    legacy_manifest = core.read_json(old/"settings.json") if (old/"settings.json").exists() else {}
    compatible = (legacy_manifest.get("fit")==core.FIT and legacy_manifest.get("config_sha256")==digest(core.TRUE_CONFIG)
                  and legacy_manifest.get("device")==args.device)
    details = []
    for n in args.calibration_sizes:
        for r in range(args.calibration_repeats):
            savedpath = old/f"n_{n}_repeat_{r}.json"
            out = target/"fits"/f"n_{n}_repeat_{r}.json"
            if out.exists():
                row = core.read_json(out)
            else:
                if savedpath.exists() and not args.no_reuse and compatible:
                    p = core.parameters(core.read_json(savedpath))
                    source = str(savedpath)
                else:
                    # Keep the same nested calibration design and reproducible fit streams.
                    pool = core.sample(evaluator.true, core.random_stream(2026,r,51), max(args.calibration_sizes))[0]
                    p, training = fitter(pool[:n], int(core.random_stream(2026,r,52).integers(0,2**32)), args)
                    source = "new"
                    atomic_json(target/"models"/f"n_{n}_repeat_{r}.json",
                                {**{k:v.tolist() for k,v in p.items()}, "training":training})
                row = {"n": n, "repeat":r, "source":source, **evaluator.evaluate(p)}
                atomic_json(out, row)
            details.append(row)
        print(f"Calibration reevaluated n={n} ({args.calibration_repeats} models)", flush=True)
    rows = []
    for n in args.calibration_sizes:
        for group in GROUPS:
            values = np.array([x["groups"][group]["density_error"] for x in details if x["n"]==n])
            sd = float(values.std(ddof=1)) if len(values)>1 else 0.
            rows.append({"n":n,"group":group,"mean":float(values.mean()),"sd":sd,
                         "se":sd/np.sqrt(len(values)), "fits":len(values)})
    atomic_json(target/"summary.json", rows)
    core.write_csv(target/"summary.csv", rows)
    fig, ax = plt.subplots(figsize=(7,5))
    for g in GROUPS:
        subset = [r for r in rows if r["group"]==g]
        ax.errorbar([r["n"] for r in subset],[r["mean"] for r in subset],
                    yerr=[r["se"] for r in subset],marker="o",label=g)
    ax.set(xscale="log",xlabel="Direct real-only training size",ylabel="Normalized density error")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(target/"calibration.png",dpi=180); plt.close(fig)
    return rows


def tail_summary(reports, args):
    tail = [r for r in reports if r["generation"] > args.generations-args.tail]
    values = {}
    for group in GROUPS:
        values[group] = {m:float(np.mean([r["groups"][group][m] for r in tail])) for m in METRICS}
        d = np.array([r["groups"][group]["density_error"] for r in tail])
        half = len(d)//2
        relative_shift = float(abs(d[:half].mean()-d[half:].mean())/max(d.mean(),1e-12)) if half else None
        values[group].update(tail_evaluations=len(d),relative_half_shift=relative_shift,
                             stable=bool(len(d)>=5 and args.generations>=args.tail and relative_shift<=.2))
    return values


def run_case(args, evaluator, fitter, mode, ns, lam, allow_train):
    dest = args.output/recipe_name(mode, ns, lam)
    if (dest/"case.json").exists():
        old=core.read_json(dest/"case.json")
        if [x["seed"] for x in old["seeds"]]==args.seeds:
            print(f"SKIP complete {mode} lambda={lam:g} ns={ns}",flush=True)
            return True
    summaries, origins = [], []
    for seed in args.seeds:
        reports, origin = run_seed(args,evaluator,fitter,mode,ns,lam,seed,allow_train)
        if reports is None:
            return False
        summaries.append({"seed":seed, "source":origin, "groups":tail_summary(reports,args)})
        origins.append(origin)
    atomic_json(dest/"case.json",{"mode":mode,"n_synthetic":ns,"lambda":lam,
                                  "seeds":summaries,"sources":origins})
    print(f"COMPLETE {mode} lambda={lam:g} ns={ns} ({origins})",flush=True)
    return True


def mean_ci(values):
    values = np.asarray(values)
    mean = float(values.mean())
    if len(values)<2:
        return mean,None,None
    margin = float(student_t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
    return mean,mean-margin,mean+margin


def analyze(args, calibrations):
    cases = [core.read_json(p) for p in args.output.glob("*/*/*/case.json")]
    controls = {c["mode"]:{r["seed"]:r["groups"] for r in c["seeds"]}
                for c in cases if c["n_synthetic"]==0}
    summary, per_seed = [], []
    for c in cases:
        if c["mode"]=="synthetic":
            continue
        for group in GROUPS:
            cal = [r for r in calibrations if r["group"]==group]
            sizes = [r["n"] for r in cal]; errors = [r["mean"] for r in cal]
            baseline = errors[sizes.index(args.n_real)]
            seeds = c["seeds"]
            d = [s["groups"][group]["density_error"] for s in seeds]
            mean, low, high = mean_ci(d)
            matched = core.match_effective_size(sizes,errors,mean)
            stable = all(s["groups"][group]["stable"] for s in seeds)
            paired = controls.get(c["mode"],{})
            effects = [paired[s["seed"]][group]["density_error"]-s["groups"][group]["density_error"]
                       for s in seeds if s["seed"] in paired]
            effect, effect_lo, effect_hi = mean_ci(effects) if effects else (None,None,None)
            control_mean = float(np.mean([paired[s["seed"]][group]["density_error"] for s in seeds
                                         if s["seed"] in paired])) if effects else None
            ne = matched["n_effective"]
            status = matched["status"] if stable else matched["status"]+"_tail_screen_failed"
            row = {"mode":c["mode"],"lambda":c["lambda"],"n_synthetic":c["n_synthetic"],"group":group,
                   "n_seeds":len(seeds),"tail_density_error":mean,"ci_low":low,"ci_high":high,
                   **{m:float(np.mean([s["groups"][group][m] for s in seeds])) for m in METRICS if m!="density_error"},
                   "direct_real_baseline":baseline,"relative_benefit":(baseline-mean)/baseline,
                   "matched_loop_baseline":control_mean,"paired_benefit":effect,"paired_ci_low":effect_lo,
                   "paired_ci_high":effect_hi,
                   "paired_relative_benefit":effect/control_mean if effect is not None and control_mean else None,
                   "effective_size":ne,"effective_ratio":ne/args.n_real if ne is not None else None,
                   "stationarity_screen":stable,"effective_status":status}
            summary.append(row)
            for s in seeds:
                v = s["groups"][group]
                match = core.match_effective_size(sizes,errors,v["density_error"])
                per_seed.append({"mode":c["mode"],"lambda":c["lambda"],"n_synthetic":c["n_synthetic"],
                                 "group":group,"seed":s["seed"],"source":s["source"],**v,
                                 "effective_size":match["n_effective"],"effective_status":match["status"]})
    summary.sort(key=lambda r:(r["mode"],r["group"],-r["lambda"],r["n_synthetic"]))
    total=2+2*len(args.synthetic_sizes)*len(args.lambdas)
    completed=sum(c["mode"] in ("fixed","fresh") for c in cases)
    atomic_json(args.output/"progress.json",{"completed_training_conditions":completed,
                "planned_training_conditions":total,"remaining_training_conditions":total-completed,
                "completed_fully_synthetic_conditions":sum(c["mode"]=="synthetic" for c in cases)})
    if summary:
        atomic_json(args.output/"results.json",summary)
        core.write_csv(args.output/"results.csv",summary)
        core.write_csv(args.output/"tail_per_seed.csv",per_seed)
        plot_heatmaps(args,summary)
    return summary


def plot_heatmaps(args, summary):
    for metric,label,name,center in (("relative_benefit","Relative gain vs direct real-only","benefit_direct",0.),
                                      ("paired_relative_benefit","Relative gain vs matched loop","benefit_paired",0.),
                                      ("effective_ratio","Finite-window equivalent size / real budget","effective_ratio",1.)):
        fig, axes = plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True,layout="constrained")
        allvals=[abs(r[metric]-center) for r in summary if r[metric] is not None]
        bound=max(allvals+[.1])
        lam_order=sorted(args.lambdas,reverse=True)
        for ax,(mode,group) in zip(axes.flat,[(m,g) for m in ("fixed","fresh") for g in ("rare","common")]):
            arr=np.full((len(lam_order),len(args.synthetic_sizes)),np.nan)
            flags=np.zeros(arr.shape,bool)
            for r in summary:
                if r["mode"]==mode and r["group"]==group and r["n_synthetic"] in args.synthetic_sizes and r["lambda"] in args.lambdas and r[metric] is not None:
                    i,j=lam_order.index(r["lambda"]),args.synthetic_sizes.index(r["n_synthetic"])
                    arr[i,j]=r[metric]; flags[i,j]=not r["stationarity_screen"]
            im=ax.imshow(arr,cmap="RdYlGn",vmin=center-bound,vmax=center+bound,aspect="auto")
            for i,j in zip(*np.where(np.isfinite(arr))):
                ax.text(j,i,f"{arr[i,j]:.2f}"+("*" if metric=="effective_ratio" and flags[i,j] else ""),ha="center",va="center",fontsize=8)
            ax.set(title=f"{mode} / {group}",xticks=range(len(args.synthetic_sizes)),xticklabels=args.synthetic_sizes,
                   yticks=range(len(lam_order)),yticklabels=[f"{x:g}" for x in lam_order],xlabel="Synthetic per generation",ylabel="lambda")
        fig.colorbar(im,ax=axes.ravel().tolist(),label=label)
        if metric=="effective_ratio": fig.suptitle("* tail stability screen not passed; not a stationary estimate")
        fig.savefig(args.output/f"{name}.png",dpi=170);plt.close(fig)


def neutral_baseline(args,evaluator):
    """Neutral multinomial drift with matched observation schedule and initial region mass."""
    wanted=generations(args)
    dest=args.output/"neutral"
    if all((dest/f).exists() for f in ("summary.json","survival.csv","survival.png")):
        print("SKIP complete neutral baseline",flush=True)
        return
    dest.mkdir(parents=True,exist_ok=True)
    p0=evaluator.region_mass(core.parameters(core.read_json(core.FIRST_MODEL)))
    rng=np.random.default_rng(83771)
    n=args.null_repeats
    p=np.broadcast_to(p0,(n,len(p0))).copy()
    alive=np.ones_like(p,dtype=bool)
    masks={"rare":evaluator.rare,"common":~evaluator.rare}
    saved=[]
    gmm_curves={}
    for seed in args.seeds:
        directory=args.output/recipe_name("synthetic",2000,1.)/f"seed_{seed}/metrics"
        if not all((directory/f"generation_{g:04d}.json").exists() for g in wanted):
            continue
        mass=np.array([core.read_json(directory/f"generation_{g:04d}.json")["classes"]["mass"] for g in wanted])
        gmm_curves[seed]=np.logical_and.accumulate(mass>=(.1*p0),axis=0)
    if not gmm_curves: return
    group_count=len(gmm_curves)
    null_ensembles=n//group_count
    if not null_ensembles:
        raise ValueError("More null replicates than GMM seeds are required")
    sums={g:np.zeros(n) for g in masks}
    last_s={g:np.ones(n) for g in masks}
    last_gen=1
    for gen in range(1,args.generations+1):
        if gen>1:
            p = rng.multinomial(2000,p)/2000
        if gen not in wanted: continue
        alive &= (p>=.1*p0)
        idx=wanted.index(gen)
        row={"generation":gen}
        for group,mask in masks.items():
            sim=alive[:,mask].mean(axis=1)
            actual=np.array([g[idx,mask].mean() for g in gmm_curves.values()])
            ensemble=sim[:null_ensembles*group_count].reshape(null_ensembles,group_count).mean(axis=1)
            sums[group]+=(gen-last_gen)*(last_s[group]+sim)/2
            last_s[group]=sim
            row.update({f"{group}_neutral":float(sim.mean()),f"{group}_neutral_q025":float(np.quantile(ensemble,.025)),
                        f"{group}_neutral_q975":float(np.quantile(ensemble,.975)),f"{group}_gmm":float(actual.mean()),
                        f"{group}_gmm_min":float(actual.min()),f"{group}_gmm_max":float(actual.max()),
                        f"{group}_excess":float(sim.mean()-actual.mean())})
        row["excess_difference"]=row["rare_excess"]-row["common_excess"]
        saved.append(row)
        last_gen=gen
    core.write_csv(dest/"survival.csv",saved)
    x=np.array([r["generation"] for r in saved])
    rmst=[]
    for group in masks:
        nr=float(np.trapezoid([r[f"{group}_neutral"] for r in saved],x))
        gm=float(np.trapezoid([r[f"{group}_gmm"] for r in saved],x))
        sample=sums[group][:null_ensembles*group_count].reshape(null_ensembles,group_count).mean(axis=1)
        rmst.append({"group":group,"neutral_rmst":nr,"gmm_rmst":gm,
                     "relative_loss":1-gm/nr if nr else None,
                     "null_mean_rmst_q025":float(np.quantile(sample,.025)),
                     "null_mean_rmst_q975":float(np.quantile(sample,.975)),
                     "monte_carlo_lower_tail_p":float((1+(sample<=gm).sum())/(1+len(sample)))})
    atomic_json(dest/"summary.json",{"replicates":n,"null_ensembles_of_gmm_seed_count":null_ensembles,"resolution":"first observed crossing at shared evaluations",
                                    "threshold":"10% of generation-1 region mass","gmm_seeds":list(gmm_curves),"rmst":rmst})
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for group in masks:
        line,=axes[0].plot(x,[r[f"{group}_neutral"] for r in saved],ls="--",label=f"{group} neutral")
        axes[0].fill_between(x,[r[f"{group}_neutral_q025"] for r in saved],
                             [r[f"{group}_neutral_q975"] for r in saved],color=line.get_color(),alpha=.10)
        axes[0].plot(x,[r[f"{group}_gmm"] for r in saved],label=f"{group} GMM")
        axes[1].plot(x,[r[f"{group}_excess"] for r in saved],label=group)
    axes[1].plot(x,[r["excess_difference"] for r in saved],label="rare minus common",color="black")
    axes[1].axhline(0,color="gray",ls=":")
    for ax in axes: ax.set(xlabel="Generation");ax.legend();ax.grid(alpha=.2)
    axes[0].set(ylabel="Survival fraction",ylim=(-.02,1.02));axes[1].set(ylabel="Excess collapse vs neutral")
    fig.savefig(dest/"survival.png",dpi=180);plt.close(fig)
    print("Neutral baseline complete",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("reanalyze","baselines","all","summarize"),default="all")
    parser.add_argument("--output",type=Path,default=core.ROOT/"outputs/rare_class_study")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--generations",type=int,default=2000)
    parser.add_argument("--eval-every",type=int,default=20)
    parser.add_argument("--tail",type=int,default=500)
    parser.add_argument("--n-real",type=int,default=200)
    parser.add_argument("--seeds",type=int,nargs="+",default=[0,1,2,3,4])
    parser.add_argument("--synthetic-sizes",type=int,nargs="+",default=list(SYNTHETIC_SIZES))
    parser.add_argument("--lambdas",type=float,nargs="+",default=list(LAMBDAS))
    parser.add_argument("--calibration-sizes",type=int,nargs="+",default=[100,200,400,800,1600,3200,6400,12800])
    parser.add_argument("--calibration-repeats",type=int,default=50)
    parser.add_argument("--overlap-power",type=int,default=11)
    parser.add_argument("--null-repeats",type=int,default=5000)
    parser.add_argument("--no-reuse",action="store_true")
    args=parser.parse_args()
    args.calibration_sizes=sorted(set(args.calibration_sizes+[args.n_real]))
    if min(args.generations,args.eval_every,args.tail,args.calibration_repeats,args.null_repeats)<=0 or args.n_real<25:
        parser.error("Invalid study sizes")
    if not (all(0<x<=1 for x in args.lambdas) and all(n>0 for n in args.synthetic_sizes)):
        parser.error("Use lambda in (0,1] and positive synthetic sizes")
    args.output.mkdir(parents=True,exist_ok=True)
    manifest={k:v for k,v in vars(args).items() if k not in ("phase","output")}
    manifest.update(first_model_sha256=digest(core.FIRST_MODEL),true_config_sha256=digest(core.TRUE_CONFIG),
                    fit=core.FIT,evaluation="fixed stratified Sobol density overlap; numerical Gaussian region probabilities",
                    threshold_ratio=.1,version=1)
    mp=args.output/"manifest.json"
    if mp.exists() and core.read_json(mp)!=manifest:
        parser.error("Output manifest differs; use an independent --output directory")
    atomic_json(mp,manifest)
    if args.phase=="summarize":
        analyze(args,core.read_json(args.output/"calibration/summary.json"))
        return
    evaluator=RegionEvaluator(overlap_power=args.overlap_power)
    fitter=fit_for_device(args)
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        cal=calibration(args,evaluator,fitter)
        for lam in (1.,.8,.5):
            run_case(args,evaluator,fitter,"synthetic",2000,lam,args.phase=="all")
        neutral_baseline(args,evaluator)
        # Reuse every compatible saved model before beginning expensive new fits.
        for lam in args.lambdas:
            for ns in args.synthetic_sizes:
                path=args.output/recipe_name("fresh",ns,lam)/"case.json"
                if not path.exists() and run_case(args,evaluator,fitter,"fresh",ns,lam,False):
                    analyze(args,cal)
        if args.phase in ("all","baselines"):
            for mode in ("fixed","fresh"):
                path=args.output/recipe_name(mode,0,1.)/"case.json"
                if not path.exists():
                    run_case(args,evaluator,fitter,mode,0,1.,True)
                    analyze(args,cal)
        if args.phase=="all":
            # Complete matched lambda=1 and .8 comparisons before the finer grid.
            for lam in args.lambdas:
                for ns in args.synthetic_sizes:
                    for mode in ("fixed","fresh"):
                        path=args.output/recipe_name(mode,ns,lam)/"case.json"
                        if not path.exists():
                            run_case(args,evaluator,fitter,mode,ns,lam,True)
                            analyze(args,cal)
        analyze(args,cal)
    print(f"Phase {args.phase} completed in {time.perf_counter()-start:.1f}s",flush=True)


if __name__=="__main__":
    main()
