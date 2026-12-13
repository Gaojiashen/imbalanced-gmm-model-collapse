"""Reproduce the revised report figures using existing experimental outputs.

No GMM is fitted here. The early neutral Monte Carlo calculation reproduces
the fixed 600,000-path validation (seed 83772), using the saved GMM checkpoints.
"""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np


PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
STUDY = ROOT / 'outputs' / 'rare_class_study'
VALID = ROOT / 'outputs' / 'collapse_validation'
FIG = PAPER / 'figures' / 'revised'
DATA = PAPER / 'data' / 'revised'
FIG.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
RARE, COMMON, NEUTRAL = '#ce7627', '#18899a', '#344d63'
CMAP = LinearSegmentedColormap.from_list('loss_gain', ['#b74947','#f5f5f5','#18899a'])
LAMBDAS = [1.00, .95, .90, .80, .60, .50]
SIZES = [200, 800, 1800, 3800]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.labelsize':9.5,
    'axes.titlesize':10.5,'axes.spines.top':False,'axes.spines.right':False,
    'legend.fontsize':8,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
    'pdf.fonttype':42,'ps.fonttype':42,'axes.grid':False})


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight', pad_inches=.04)
    fig.savefig(FIG / f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)


def target_figure(config):
    means=np.asarray(config['means']); weights=np.asarray(config['weights'])
    rare=np.zeros(len(weights),bool); rare[config['rare_component_indices_zero_based']]=True
    fig,ax=plt.subplots(1,2,figsize=(6.3,2.55),gridspec_kw={'width_ratios':[1,1.25]},layout='constrained')
    for mask,color,label in [(rare,RARE,'Rare (1% each)'),(~rare,COMMON,'Common (4.75% each)')]:
        ax[0].scatter(means[mask,0],means[mask,1],s=weights[mask]*7000,c=color,edgecolor='white',linewidth=.5,label=label)
    ax[0].set(xlim=(-2.5,2.5),ylim=(-2.5,2.5),xticks=range(-2,3),yticks=range(-2,3),xlabel='$x_1$',ylabel='$x_2$',title='(a) Target component centres',aspect='equal')
    ax[0].legend(loc='upper center',bbox_to_anchor=(.5,-.21),frameon=False,ncol=1,markerscale=.55)
    p=np.array([.01,.0475]); cv=100*np.sqrt((1-p)/(2000*p))
    bars=ax[1].barh([1,0],cv,color=[RARE,COMMON],height=.42)
    ax[1].set(yticks=[1,0],yticklabels=['Rare','Common'],xlim=(0,27),xlabel='Relative conditional SD (%)',title='(b) Finite-sample fluctuations')
    ax[1].bar_label(bars,labels=[f'{v:.2f}%' for v in cv],padding=3,fontsize=9)
    ax[1].grid(axis='x',alpha=.22); ax[1].set_axisbelow(True)
    save(fig,'F01_target_and_noise')


def pilot_figure():
    rows=read_csv(STUDY/'neutral'/'survival.csv')
    x=np.array([int(r['generation']) for r in rows])
    fig,axs=plt.subplots(1,2,figsize=(6.3,2.65),layout='constrained',sharey=True)
    for ax,g,color,title in zip(axs,['rare','common'],[RARE,COMMON],['(a) Rare modes','(b) Common modes']):
        series=lambda k: np.array([float(r[g+'_'+k]) for r in rows])
        ax.fill_between(x,series('gmm_min'),series('gmm_max'),color=color,alpha=.16,label='GMM seed range')
        ax.fill_between(x,series('neutral_q025'),series('neutral_q975'),color=NEUTRAL,alpha=.13,label='95% null band')
        ax.plot(x,series('neutral'),color=NEUTRAL,lw=1.8,label='Neutral mean')
        ax.plot(x,series('gmm'),color=color,lw=1.8,label='GMM mean')
        ax.set(xscale='log',xlim=(1,2000),ylim=(-.01,1.02),xticks=[1,10,100,500,2000],xticklabels=['1','10','100','500','2000'],xlabel='Generation (log scale)',title=title)
        ax.grid(True,alpha=.18)
    axs[0].set_ylabel('Survival fraction')
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False,fontsize=7.8)
    save(fig,'F02_pilot_survival')


def early_validation(rare_indices):
    manifest=read_json(VALID/'manifest.json'); seeds=manifest['seeds']
    assert seeds==list(range(5,65))
    generations=np.array([g for g in manifest['checkpoints'] if g<=100],int)
    mass=np.array([[read_json(VALID/f'seed_{s}'/f'generation_{g:04d}.json')['region_mass']
                    for g in generations] for s in seeds])
    assert mass.shape==(60,9,25)
    p0=mass[0,0]; np.testing.assert_allclose(mass[:,0],np.broadcast_to(p0,(60,25)),rtol=0,atol=1e-12)
    rare_indices=np.array(rare_indices,int)
    survival=np.logical_and.accumulate(mass>=.1*p0,axis=1)[:,:,rare_indices].mean(axis=2)
    saved=read_csv(VALID/'survival_per_seed_0100.csv')
    assert len(saved)==60*len(generations)
    for row in saved:
        np.testing.assert_allclose(float(row['rare_survival']),survival[seeds.index(int(row['seed'])),np.searchsorted(generations,int(row['generation']))])
    gmm_rmst=np.trapezoid(survival,generations,axis=1)
    # Marginalizing the twenty common modes into one remainder is exact for
    # the rare-mode multinomial process and avoids unnecessary simulation.
    p0rare=p0[rare_indices]; probs=np.r_[p0rare,1-p0rare.sum()]
    rng=np.random.default_rng(83772); group_count=10000; batch=6000
    values=[]
    for _ in range(group_count*60//batch):
        p=np.broadcast_to(probs,(batch,len(probs))).copy()
        alive=np.ones((batch,5),bool); curves=[]
        for t in range(1,101):
            if t>1: p=rng.multinomial(2000,p)/2000
            if t in generations:
                alive &= p[:,:5]>=.1*p0rare
                curves.append(alive.mean(axis=1))
        values.append(np.array(curves).T)
    null=np.concatenate(values,axis=0)
    assert len(null)==600000
    null_ensembles=null.reshape(group_count,60,-1).mean(axis=1)
    null_rmst=np.trapezoid(null_ensembles,generations,axis=1)
    obs=gmm_rmst.mean(); lower=int((null_rmst<=obs).sum())
    pvalue=(1+lower)/(group_count+1)
    lo,hi=np.quantile(null_ensembles,[.025,.975],axis=0)
    result={'gmm_seeds':seeds,'rng_seed':83772,'null_paths':len(null),'null_ensembles':group_count,
            'paths_per_ensemble':60,'null_rmst':float(null_rmst.mean()),'gmm_rmst':float(obs),
            'null_rmst_q025_q975':np.quantile(null_rmst,[.025,.975]).tolist(),
            'lower_tail_count':lower,'monte_carlo_lower_tail_p':float(pvalue),
            'gmm_seed_rmst_sd':float(gmm_rmst.std(ddof=1))}
    # Ensure this regenerates the previously reported validation rather than
    # silently introducing a different experiment into the manuscript.
    assert np.isclose(obs,59.59666666666667) and lower==6185,result
    (DATA/'early_validation_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    rows=[{'generation':int(g),'neutral_mean':float(null[:,i].mean()),'neutral_q025':float(lo[i]),'neutral_q975':float(hi[i]),'gmm_mean':float(survival[:,i].mean())} for i,g in enumerate(generations)]
    write_csv(DATA/'early_survival.csv',rows)
    write_csv(DATA/'early_rmst_by_seed.csv',[{'seed':s,'rmst':float(v)} for s,v in zip(seeds,gmm_rmst)])
    fig,axs=plt.subplots(1,2,figsize=(6.3,2.67),layout='constrained')
    ax=axs[0]; ax.fill_between(generations,lo,hi,color=NEUTRAL,alpha=.15,label='95% null band')
    ax.plot(generations,null.mean(axis=0),color=NEUTRAL,lw=1.7,label='Neutral mean')
    ax.plot(generations,survival.mean(axis=0),color=RARE,lw=1.8,marker='o',ms=2.8,label='GMM mean')
    ax.set(xlim=(0,100),ylim=(0,1.03),xlabel='Generation',ylabel='Rare-mode survival',title='(a) Independent early validation'); ax.grid(alpha=.18); ax.legend(loc='lower left',frameon=False)
    ax=axs[1]; bins=np.linspace(null_rmst.min(),null_rmst.max(),31); counts,_,_=ax.hist(null_rmst,bins=bins,color='#9eb0bd',edgecolor='white',linewidth=.5)
    ax.axvline(obs,color=RARE,lw=2,label='GMM mean'); ax.axvline(null_rmst.mean(),color=NEUTRAL,ls='--',lw=1.5,label='Neutral mean')
    ax.set_ylim(0,counts.max()*1.24)
    ax.text(.98,.94,f'$p$ = {pvalue:.3f}',transform=ax.transAxes,ha='right',va='top',fontsize=9,fontweight='bold')
    ax.set(xlabel='Mean early RMST (generations)',ylabel='Null ensembles',title='(b) Monte Carlo null distribution'); ax.legend(loc='upper left',frameon=False,fontsize=7.5)
    save(fig,'F03_early_validation')
    print('Early validation',result,flush=True)


def matrix(index,mode,group,key):
    return np.array([[float(index[(mode,l,n,group)][key]) if index[(mode,l,n,group)][key] else np.nan for n in SIZES] for l in LAMBDAS])


def heat(ax,values,*,title,norm,uncertain=None,as_percent=False,highlight=None):
    im=ax.imshow(values,cmap=CMAP,norm=norm,aspect='auto')
    ax.set(xticks=range(4),xticklabels=[f'{n:,}' for n in SIZES],yticks=range(6),yticklabels=[f'{l:.2f}' for l in LAMBDAS],title=title)
    ax.set_xticks(np.arange(-.5,4,1),minor=True); ax.set_yticks(np.arange(-.5,6,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=.8); ax.tick_params(which='minor',bottom=False,left=False)
    for i,j in np.ndindex(values.shape):
        v=values[i,j]; mark='*' if uncertain is not None and uncertain[i,j] and np.isfinite(v) else ''
        if np.isnan(v): label='N/A'; color='black'
        else:
            label=(f'{v:+.1f}' if as_percent else f'{v:.0f}')+mark
            rgb=CMAP(norm(v))[:3]; color='white' if np.dot(rgb,[.2126,.7152,.0722])<.54 else '#202d34'
        ax.text(j,i,label,ha='center',va='center',fontsize=8,color=color)
    if highlight:
        i,j=highlight; ax.add_patch(plt.Rectangle((j-.5,i-.5),1,1,fill=False,edgecolor='#142f41',lw=1.8))
    for spine in ax.spines.values(): spine.set_visible(False)
    return im


def benefit_figures(index):
    norm=TwoSlopeNorm(vmin=-180,vcenter=0,vmax=40)
    fig,axs=plt.subplots(2,2,figsize=(6.3,5.2),layout='constrained',sharex=True,sharey=True)
    for i,m in enumerate(['fixed','fresh']):
        for j,g in enumerate(['rare','common']):
            vals=100*matrix(index,m,g,'paired_relative_benefit')
            lo=matrix(index,m,g,'paired_ci_low'); hi=matrix(index,m,g,'paired_ci_high')
            im=heat(axs[i,j],vals,title=f'({chr(97+2*i+j)}) {m.capitalize()} / {g}',norm=norm,uncertain=(lo<=0)&(hi>=0),as_percent=True)
            if j==0: axs[i,j].set_ylabel('Covariance scale $\\lambda$')
            if i==1: axs[i,j].set_xlabel('Synthetic sample count')
    fig.colorbar(im,ax=axs,label='Relative benefit (%)',shrink=.82,pad=.025,aspect=30,ticks=[-180,-90,0,20,40])
    save(fig,'F04_class_benefit')
    fig,axs=plt.subplots(1,2,figsize=(6.3,2.7),layout='constrained',sharey=True)
    for ax,m in zip(axs,['fixed','fresh']):
        vals=100*matrix(index,m,'overall','paired_relative_benefit')
        lo=matrix(index,m,'overall','paired_ci_low'); hi=matrix(index,m,'overall','paired_ci_high')
        im=heat(ax,vals,title=m.capitalize()+' / overall',norm=norm,uncertain=(lo<=0)&(hi>=0),as_percent=True)
        ax.set_xlabel('Synthetic sample count')
    axs[0].set_ylabel('Covariance scale $\\lambda$')
    fig.colorbar(im,ax=axs,label='Relative benefit (%)',shrink=.84,pad=.025,ticks=[-180,-90,0,20,40])
    save(fig,'FA1_overall_benefit')


def equivalent_figure(index):
    calibration=read_csv(STUDY/'calibration'/'summary.csv')
    fig=plt.figure(figsize=(6.3,5.05),layout='constrained')
    gs=fig.add_gridspec(2,2,height_ratios=[1,1.38]); ax=fig.add_subplot(gs[0,:]); axes=[fig.add_subplot(gs[1,0]),fig.add_subplot(gs[1,1])]
    for g,color in [('rare',RARE),('common',COMMON)]:
        rr=[r for r in calibration if r['group']==g]; n=np.array([int(r['n']) for r in rr]); y=np.array([float(r['mean']) for r in rr]); se=np.array([float(r['se']) for r in rr]);
        ax.errorbar(n,y,yerr=se,marker='o',ms=3.2,lw=1.5,color=color,capsize=2,label=g.capitalize())
    ax.axvline(200,color=NEUTRAL,ls=':',lw=1); ax.set(xscale='log',xticks=[100,200,400,800,1600,3200,6400,12800],xticklabels=['100','200','400','800','1,600','3,200','6,400','12,800'],xlabel='Direct real-only sample size (log scale)',ylabel='Mean density error',title='(a) Class-wise real-only calibration'); ax.legend(frameon=False); ax.grid(alpha=.18)
    norm=TwoSlopeNorm(vmin=100,vcenter=200,vmax=500)
    for j,g in enumerate(['rare','common']):
        ax=axes[j]; vals=matrix(index,'fresh',g,'effective_size'); stable=np.array([[index[('fresh',l,n,g)]['stationarity_screen']=='True' for n in SIZES] for l in LAMBDAS]);
        im=heat(ax,vals,title=f'({chr(98+j)}) Fresh / {g}',norm=norm,uncertain=~stable,highlight=(3,2)); ax.set_xlabel('Synthetic sample count')
        if j==0: ax.set_ylabel('Covariance scale $\\lambda$')
    fig.colorbar(im,ax=axes,label='Equivalent real sample size',shrink=.86,pad=.025,ticks=[100,200,350,500])
    save(fig,'F05_effective_samples')


def main():
    config=read_json(ROOT/'settings'/'gao_unbalanced_true_gmm.json')
    rows=read_csv(STUDY/'results.csv')
    idx={(r['mode'],float(r['lambda']),int(r['n_synthetic']),r['group']):r for r in rows}
    assert len(rows)==150
    target_figure(config); pilot_figure()
    early_validation(config['rare_component_indices_zero_based'])
    benefit_figures(idx); equivalent_figure(idx)
    # A compact provenance record and an exact table useful for the appendix.
    selected=[]
    for l,n in [(.9,3800),(.8,1800),(.6,800),(.5,800)]:
        for g in ['rare','common']:
            r=idx[('fresh',l,n,g)]
            selected.append({k:r[k] for k in ['mode','lambda','n_synthetic','group','tail_density_error','matched_loop_baseline','paired_relative_benefit','paired_benefit','paired_ci_low','paired_ci_high','effective_size','stationarity_screen']})
    write_csv(DATA/'selected_opposite_effects.csv',selected)
    print(f'Figures saved to {FIG}',flush=True)


if __name__=='__main__':
    main()
