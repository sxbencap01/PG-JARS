"""Python-only Nature-style figures with source-data, 4-regime palette, and theory/modern-baseline support."""
from pathlib import Path
import html
import string
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from .io import write_json,sha

COLORS={
    'Unweighted':'#7D8389','MarginalIW':'#527FA3','IPF_Marginal':'#3B6E8C','JointIW':'#236783',
    'Controlled_M':'#817098','Controlled_J':'#238B83','Controlled_J_high_ESS_floor':'#4EA89B',
    'Entropy_M':'#9B6B9E','Entropy_J':'#197278',
    'CalSourceBlend':'#8D744B','DirectCal':'#B18856','CalVarianceBlend':'#C87D32','CalResidualShrinkage':'#B83B2A',
    'DC_IW':'#A37A93','KMM':'#6E8265','OT_Sinkhorn':'#5B8E7D','Hybrid_MetaFeat_J':'#2D4F6C',
    'pi_joint':'#1F5A8A','pi_bal':'#1C7C54','pi_joint_CalCV':'#C86D51','pi_bal_CalCV':'#D49A6A',
    'pi_joint_feature_pool':'#6A4C93',
}
REGIME_COLORS={
    'S':'#236783',
    'R_sensitivity':'#238B83',
    'R_background_only':'#C86D51',
    'R_positive_floor':'#817098',
}
MARKERS=['o','s','^','D','v','P','X','h','<','>','*']
DISPLAY={
    'coco_control':'COCO control',
    'coco_visdrone':'COCO to VisDrone',
    'aerial_uavdt':'UAVDT, 6 paradigms',
    'aitod_control':'AI-TOD control',
    'coco_bdd':'BDD group holdout',
    'coco_exdark':'COCO to ExDark (low-light)',
    'coco_voc2007':'COCO to VOC 2007',
}


def style():
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'svg.fonttype':'none','pdf.fonttype':42,
        'font.size':6.5,'axes.titlesize':7,'axes.labelsize':6.5,'xtick.labelsize':6,'ytick.labelsize':6,'legend.fontsize':5.8,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.grid':False,'legend.frameon':False,'figure.facecolor':'white'})


def _canvas(n=6):
    cols=2 if n in {2,4} else min(3,max(1,n));rows=int(np.ceil(max(1,n)/cols))
    height_mm=95. if rows==1 else (160. if rows==2 else 210.)
    fig,axes=plt.subplots(rows,cols,figsize=(183./25.4,height_mm/25.4),squeeze=False)
    bottom=.24 if rows==1 else (.18 if rows==2 else .14)
    fig.subplots_adjust(left=.10,right=.98,bottom=bottom,top=.90,wspace=.55,hspace=.65)
    for ax in axes.flat[n:]:ax.set_visible(False)
    return fig,list(axes.flat[:n]),height_mm


def build_figures(run,config):
    style();out=run/'figures';out.mkdir(parents=True,exist_ok=True);source=out/'source_data';source.mkdir(exist_ok=True)
    tabledir=run/'tables';names=sorted(p.name for p in (run/'datasets').iterdir() if p.name!='historical');inventory=[]
    atlas=PdfPages(out/'figure_atlas.pdf')
    def save(fig,height_mm,fid,title,caption,inputs,frames):
        for frame,label in frames:frame.to_csv(source/(fid+'_'+label+'.csv'),index=False,encoding='utf-8-sig')
        fig.canvas.draw()
        for i,ax in enumerate(a for a in fig.axes if a.get_visible()):
            ax.text(-.14,1.07,string.ascii_lowercase[i],transform=ax.transAxes,fontweight='bold',fontsize=8)
        fig.savefig(out/(fid+'.pdf'))
        fig.savefig(out/(fid+'.svg'))
        fig.savefig(out/(fid+'.png'),dpi=300)
        fig.savefig(out/(fid+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
        atlas.savefig(fig)
        inventory.append({'id':fid,'title':title,'caption':caption,'source_files':[{'path':str(p.relative_to(run)).replace('\\','/'),'sha256':sha(p)} for p in inputs],
                          'width_mm':183,'height_mm':int(height_mm),'uncertainty_defined':True,'visual_QA':'manual_inspection_required_after_full_run',
                          'source_row_counts':{label:len(frame) for frame,label in frames},'missing_values':'retained_in_source_tables; unevaluable points are not imputed as zero'})
        plt.close(fig)

    # Fig 1: data/role support across all active cases
    supports=[]
    for name in names:
        d=pd.read_csv(tabledir/name/'ROLE_SUPPORT.csv');d['case']=name;supports.append(d)
    support=pd.concat(supports,ignore_index=True);fig,axes,hmm=_canvas(len(names))
    for ax,name in zip(axes,names):
        d=support[(support.case==name)&support.role.isin(['Cal','Eval'])]
        for i,role in enumerate(['Cal','Eval']):
            z=d[d.role==role];ax.plot(np.arange(len(z)),z.positive_groups,MARKERS[i]+'-',color=['#527FA3','#238B83'][i],label=role,ms=3,lw=.8)
        z_ev=d[d.role=='Eval']
        ticks=np.arange(len(z_ev))[::max(1,int(np.ceil(len(z_ev)/10)))];labels=z_ev['class'].tolist()
        ax.set(xticks=ticks,xticklabels=[str(labels[i]) for i in ticks],xlabel='Frozen class ID',ylabel='Positive groups (count)',title=DISPLAY.get(name,name))
    axes[0].legend();save(fig,hmm,'F01_role_support','Support precedes evaluation','Cal/Eval positive groups shown for every frozen class.',[tabledir/n/'ROLE_SUPPORT.csv' for n in names],[(support,'support')])

    # Fig 2: Endpoint alignment (Score vs Gap, CommonBias vs CenteredRMS) directly from NEW PER_TASK.csv
    pt_frames=[];pt_inputs=[]
    for name in names:
        ptp=tabledir/name/'PER_TASK.csv'
        if ptp.exists():
            df=pd.read_csv(ptp)
            df=df[(df.budget==config['primary_budget'])&(df.regime==config['primary_regime'])&df.method.isin(['Controlled_M','Controlled_J'])]
            if not df.empty:pt_frames.append(df);pt_inputs.append(ptp)
    if pt_frames:
        pt_all=pd.concat(pt_frames,ignore_index=True)
        agg=pt_all.groupby(['case','task','method'])[['Score','Gap','CommonBias','CenteredRMS']].mean().reset_index()
        m=agg[agg.method=='Controlled_M'];j=agg[agg.method=='Controlled_J']
        z=m.merge(j,on=['case','task'],suffixes=('_M','_J'))
        if not z.empty:
            fig,axes,hmm=_canvas(2)
            case_palette=['#236783','#C86D51','#817098','#238B83','#B18856','#6E8265']
            for ci,cname in enumerate(sorted(z.case.unique())):
                zc=z[z.case==cname];col=case_palette[ci%len(case_palette)]
                axes[0].scatter(zc.Score_J-zc.Score_M,zc.Gap_J-zc.Gap_M,c=col,marker=MARKERS[ci%len(MARKERS)],s=18,label=DISPLAY.get(cname,cname))
                axes[1].scatter(zc.CommonBias_J-zc.CommonBias_M,zc.CenteredRMS_J-zc.CenteredRMS_M,c=col,marker=MARKERS[ci%len(MARKERS)],s=18,label=DISPLAY.get(cname,cname))
            axes[0].axhline(0,color='.6',lw=.5);axes[0].axvline(0,color='.6',lw=.5)
            axes[1].axhline(0,color='.6',lw=.5);axes[1].axvline(0,color='.6',lw=.5)
            axes[0].set(xlabel='J minus M Score error (AP points)',ylabel='J minus M Gap error (AP points)',title='Score versus pairwise Gap alignment')
            axes[1].set(xlabel='J minus M common bias (AP points)',ylabel='J minus M centred RMS (AP points)',title='Shared versus differential error')
            handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,.01))
            save(fig,hmm,'F02_endpoint_alignment','Score and comparison are distinct','Every active-run task at primary budget/regime, averaged over Cal designs (J minus M).',pt_inputs,[(z,'paired_conditions')])

    # Fig 3 and supplement: realised dose with distinct colors for all 4 regimes
    doses=[pd.read_csv(tabledir/name/'DOSE_SUMMARY.csv') for name in names]
    dose=pd.concat(doses,ignore_index=True)
    for metric,fid in [('Gap','F03_matching_dose'),('Regret','S01_dose_regret')]:
        fig,axes,hmm=_canvas(len(names))
        for ax,name in zip(axes,names):
            for i,regime in enumerate(config['regimes']):
                col=REGIME_COLORS.get(regime,['#236783','#238B83','#C86D51','#817098'][i%4])
                for scope,ls,tag in [('common_all5_success','-','all5'),('complete_policy','--','complete')]:
                    z=dose[(dose.case==name)&(dose.regime==regime)&(dose.scope==scope)].sort_values('lambda')
                    if z.empty or z.TV_Cal.isna().all():continue
                    ax.plot(z.TV_Cal,z[metric],marker=MARKERS[i%len(MARKERS)],ls=ls,color=col,ms=2.8,lw=.85 if ls=='-' else .65,alpha=1.0 if ls=='-' else .65,label=f'{regime} ({tag})')
            ax.set(xlabel='Achieved Cal joint TV (unitless)',ylabel=metric+' error (AP points)' if metric=='Gap' else 'Detector regret (AP points)',title=DISPLAY.get(name,name))
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=4,loc='lower center',bbox_to_anchor=(.5,.005))
        save(fig,hmm,fid,'Achieved matching and utility','Solid: common all-five-success Cal designs; dashed: complete policy including fallbacks. All regimes use distinct colors.',[tabledir/n/'DOSE_SUMMARY.csv' for n in names],[(dose,'all_scopes')])

    # Fig 4: all base + modern baselines + deployed selectors at primary budget
    utility=pd.concat([pd.read_csv(tabledir/name/'UTILITY_BY_DESIGN.csv') for name in names],ignore_index=True)
    methods=['Unweighted','MarginalIW','IPF_Marginal','JointIW','Controlled_M','Controlled_J','Entropy_J',
             'DC_IW','KMM','OT_Sinkhorn','Hybrid_MetaFeat_J','DirectCal','CalSourceBlend','CalVarianceBlend','CalResidualShrinkage','pi_joint','pi_joint_CalCV']
    fig,axes,hmm=_canvas(len(names))
    for ax,name in zip(axes,names):
        d=utility[(utility.case==name)&(utility.budget==config['primary_budget'])&(utility.regime==config['primary_regime'])]
        for i,method in enumerate(methods):
            z=d[d.method==method]
            if z.empty:continue
            ax.errorbar(z.Gap.mean(),z.Regret.mean(),xerr=z.Gap.std(ddof=1),yerr=z.Regret.std(ddof=1),marker=MARKERS[i%len(MARKERS)],color=COLORS.get(method,'#555555'),ms=3,lw=.6,capsize=1,label=method)
        ax.set(xlabel='MeanTask Gap (AP points)',ylabel='MeanTask regret (AP points)',title=DISPLAY.get(name,name))
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=5,loc='lower center',bbox_to_anchor=(.5,.005))
    save(fig,hmm,'F04_natural_utility','Utility across metadata, feature, OT, and Cal shrinkage estimators','Points are means over Cal designs at fixed Eval; whiskers are Cal-design SD.',[tabledir/n/'UTILITY_BY_DESIGN.csv' for n in names],[(utility,'complete_design_utility')])

    # Fig 5: two-level strategy losses
    losses=pd.concat([pd.read_csv(tabledir/n/'TWO_LEVEL_LOSSES.csv') for n in names],ignore_index=True);fig,axes,hmm=_canvas(len(names))
    sel_show=[s for s in ['pi_joint','pi_bal','pi_joint_CalCV','pi_bal_CalCV','pi_joint_feature_pool'] if s in set(losses.selector)]
    for ax,name in zip(axes,names):
        d=losses[(losses.case==name)&(losses.budget==config['primary_budget'])&(losses.regime==config['primary_regime'])]
        for i,selector in enumerate(sel_show):
            z=d[d.selector==selector]
            if z.empty:continue
            ax.errorbar(z.ExcessGap.mean(),z.ProxyRegret.mean(),xerr=z.ExcessGap.std(ddof=1),yerr=z.ProxyRegret.std(ddof=1),marker=MARKERS[i%len(MARKERS)],color=COLORS.get(selector,'#555555'),ms=3.5,lw=.7,capsize=1,label=selector)
        ax.set(xlabel='Excess Gap over proxy pool (AP points)',ylabel='Proxy-selection regret loss (AP points)',title=DISPLAY.get(name,name))
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,.01))
    save(fig,hmm,'F05_proxy_selection','Distance selection has its own loss','Two-level selection losses across primary and Cal-CV/feature-pool selectors. Whiskers are Cal-design SD.',[tabledir/n/'TWO_LEVEL_LOSSES.csv' for n in names],[(losses,'all_two_level_losses')])

    # Fig 6: statistical calibration
    p=tabledir/'statistics/CALIBRATION_FULL.csv'
    if not p.exists():p=tabledir/'statistics/CALIBRATION_PILOT.csv'
    if p.exists():
        calibration=pd.read_csv(p)
        modes=sorted(calibration.score_regime.unique()) if 'score_regime' in calibration else ['separated']
        main_mode='pipeline_metadata_reweight' if 'pipeline_metadata_reweight' in modes else 'finite_source_reweight' if 'finite_source_reweight' in modes else ('overlap' if 'overlap' in modes else modes[0])
        proc_list=[pr for pr in ['joint','conditional','bounded_finite','emp_bernstein_finite','paired_t_finite','wilcoxon_hl_finite'] if any(calibration.procedure.str.endswith('_'+pr))]
        proc_colors=['#527FA3','#238B83','#817098','#C86D51','#B18856','#6E8265']
        for mode in modes:
            shown=calibration[calibration.score_regime==mode] if 'score_regime' in calibration else calibration
            fig,axes,hmm=_canvas(4)
            for ax,(metric,imbal) in zip(axes,[(m,i) for m in ['Gap','Regret'] for i in ['balanced','imbalanced']]):
                for i,method in enumerate(proc_list):
                    z=shown[(shown.procedure==metric+'_'+method)&(shown.cluster_sizes==imbal)]
                    if z.empty:continue
                    for j,mix in enumerate(sorted(z.target_mix.unique())):
                        v=z[z.target_mix==mix].sort_values('G');ax.errorbar(v.G,v.coverage,yerr=1.96*v.coverage_MC_SE,marker=MARKERS[i%len(MARKERS)],ls=['-','--',':','-.'][j%4],color=proc_colors[i%len(proc_colors)],ms=2.5,lw=.65,label=f'{method}, mix {mix:g}')
                ax.axhline(.95,color='.5',lw=.5);ax.set(xlabel='Simulated groups (count)',ylabel='Coverage (proportion)',ylim=(0,1.03),title=metric+', '+imbal)
            handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles[:12],labels[:12],ncol=3,loc='lower center',bbox_to_anchor=(.5,.005))
            fid='F06_inference_calibration' if mode==main_mode else f'S06_{mode}_calibration'
            save(fig,hmm,fid,'Inference is checked against known truth','SIMULATION ONLY; score law '+mode+'. Whiskers show approximate 95% Monte Carlo uncertainty.',[p],[(shown,'simulation')])

    # Fig 7: Quantitative Error Decomposition
    decomp_frames=[];decomp_inputs=[]
    for name in names:
        dp=tabledir/name/'STRATUM_DIAGNOSTIC_SUMMARY.csv'
        if dp.exists():
            df=pd.read_csv(dp)
            if not df.empty and 'case' in df.columns:decomp_frames.append(df);decomp_inputs.append(dp)
    if decomp_frames:
        dec=pd.concat(decomp_frames,ignore_index=True);fig,axes,hmm=_canvas(2)
        x=np.arange(len(dec));lbls=[DISPLAY.get(c,c) for c in dec.case]
        axes[0].bar(x-0.18,dec.mean_abs_composition_shift,width=0.35,color='#527FA3',label='Composition component')
        axes[0].bar(x+0.18,dec.mean_abs_conditional_shift,width=0.35,color='#C86D51',label='Within-stratum component')
        axes[0].set(xticks=x,xticklabels=lbls,ylabel='Mean |shift| (AP points)',title='Auxiliary stratum-score components')
        axes[0].tick_params(axis='x',rotation=30)
        axes[1].bar(x-0.18,dec.pairwise_gap_composition,width=0.35,color='#238B83',label='Composition pairwise gap')
        axes[1].bar(x+0.18,dec.pairwise_gap_conditional,width=0.35,color='#817098',label='Conditional pairwise gap')
        axes[1].set(xticks=x,xticklabels=lbls,ylabel='Pairwise gap component (AP points)',title='Auxiliary stratum-gap components')
        axes[1].tick_params(axis='x',rotation=30)
        axes[0].legend();axes[1].legend()
        save(fig,hmm,'F07_stratum_diagnostics','Descriptive stratum-score diagnostics','Auxiliary GT-weighted stratum AP on shared half-open strata.',decomp_inputs,[(dec,'shift_decomposition')])

    # Fig 8: observed AP remainders and retrospective composition diagnostics
    tb_frames=[];tb_inputs=[]
    for name in names:
        tbp=tabledir/name/'THEORY_DIAGNOSTICS.csv'
        if tbp.exists():
            df=pd.read_csv(tbp)
            if not df.empty and 'case' in df.columns:tb_frames.append(df);tb_inputs.append(tbp)
    if tb_frames:
        tb=pd.concat(tb_frames,ignore_index=True);fig,axes,hmm=_canvas(2)
        for ci,cname in enumerate(sorted(tb.case.unique())):
            zc=tb[tb.case==cname];col=['#236783','#C86D51','#817098','#238B83','#B18856','#6E8265'][ci%6]
            axes[0].scatter(zc.Gap_observed_triangle_envelope,zc.empirical_Gap,c=col,marker=MARKERS[ci%len(MARKERS)],s=18,label=DISPLAY.get(cname,cname))
            axes[1].scatter(zc.heuristic_ratio,zc.empirical_Gap,c=col,marker=MARKERS[ci%len(MARKERS)],s=18,label=DISPLAY.get(cname,cname))
        lim=max(float(tb.Gap_observed_triangle_envelope.max()),float(tb.empirical_Gap.max()),1.0)
        axes[0].plot([0,lim],[0,lim],ls='--',color='.5',lw=.6)
        axes[0].set(xlabel='Observed triangle envelope (AP points)',ylabel='Empirical Gap error (AP points)',title='Observed decomposition check')
        axes[1].set(xlabel='Descriptive composition ratio (unitless)',ylabel='Empirical Gap error (AP points)',title='Retrospective diagnostic; no routing')
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,.01))
        save(fig,hmm,'F08_observed_remainder','Observed remainders and composition diagnostics','Envelopes include observed AP remainders; ratios have no proven phase thresholds or deployment guarantees.',tb_inputs,[(tb,'theory_bounds')])

    # Supplement S02: Oracle anchors
    p=tabledir/'oracle/ORACLE_ANCHORS.csv'
    if p.exists():
        oracle=pd.read_csv(p);z=oracle[oracle.method=='M'].merge(oracle[oracle.method=='J'],on=['case','scenario'],suffixes=('_M','_J'));fig,axes,hmm=_canvas(2)
        case_colors=['#527FA3','#238B83','#C86D51','#817098','#B18856','#6E8265']
        for i,name in enumerate(sorted(z.case.unique())):
            d=z[z.case==name];color=case_colors[i%len(case_colors)];valid=~(d.fallback_M|d.fallback_J)
            for ax,metric in zip(axes,['Gap','Regret']):
                ax.scatter(d.TV_joint_J-d.TV_joint_M,d[metric+'_J']-d[metric+'_M'],marker=MARKERS[i%len(MARKERS)],s=18,facecolors=[color if ok else 'none' for ok in valid],edgecolors=color,label=DISPLAY.get(name,name))
                ax.axhline(0,color='.6',lw=.5);ax.axvline(0,color='.6',lw=.5);ax.set(xlabel='J minus M achieved TV (unitless)',ylabel='J minus M '+metric+' (AP points)')
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,.01))
        save(fig,hmm,'S02_oracle_anchors','Oracle metadata across control and cross-domain benchmarks','Hollow points include fallback.',[p],[(oracle,'complete_anchors')])

    # Supplement S03/S04: Budget curves including modern baselines
    base_methods=['Unweighted','IPF_Marginal','Controlled_M','Controlled_J','Entropy_J','OT_Sinkhorn','Hybrid_MetaFeat_J','DirectCal','CalVarianceBlend','CalResidualShrinkage']
    for metric,fid in [('Gap','S03_budget_gap'),('Regret','S04_budget_regret')]:
        fig,axes,hmm=_canvas(len(names))
        for ax,name in zip(axes,names):
            d=utility[(utility.case==name)&(utility.regime==config['primary_regime'])]
            for i,method in enumerate(base_methods):
                z=d[d.method==method].groupby('budget')[metric].agg(['mean','std']).reset_index()
                if z.empty:continue
                ax.errorbar(z.budget,z['mean'],yerr=z['std'],marker=MARKERS[i%len(MARKERS)],color=COLORS.get(method,'#555555'),ms=2.5,lw=.65,capsize=1,label=method)
            ax.set(xlabel='Unique Cal labels (images)',ylabel=metric+' (AP points)',title=DISPLAY.get(name,name))
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=5,loc='lower center',bbox_to_anchor=(.5,.005))
        save(fig,hmm,fid,'Budget changes evaluation utility','Every available frozen budget shown; failures remain in the complete policy.',[tabledir/n/'UTILITY_BY_DESIGN.csv' for n in names],[(utility,'complete_budget_designs')])

    # Supplement S05: Realised support along dose path (all 4 regimes distinct colors)
    fig,axes,hmm=_canvas(len(names))
    for ax,name in zip(axes,names):
        for i,regime in enumerate(config['regimes']):
            col=REGIME_COLORS.get(regime,['#236783','#238B83','#C86D51','#817098'][i%4])
            for scope,ls,tag in [('common_all5_success','-','all5'),('complete_policy','--','complete')]:
                z=dose[(dose.case==name)&(dose.regime==regime)&(dose.scope==scope)].sort_values('lambda')
                if z.empty or z.TV_Cal.isna().all():continue
                ax.plot(z.TV_Cal,z.group_ESS_ratio,marker=MARKERS[i%len(MARKERS)],ls=ls,color=col,ms=2.8,lw=.8 if ls=='-' else .6,alpha=1.0 if ls=='-' else .65,label=f'{regime} ({tag})')
        ax.set(xlabel='Achieved Cal joint TV (unitless)',ylabel='Group ESS / group count',title=DISPLAY.get(name,name))
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=4,loc='lower center',bbox_to_anchor=(.5,.005))
    save(fig,hmm,'S05_realized_support','A common ESS floor does not fix realised support','Solid: all-five-success set; dashed: complete policy.',[tabledir/n/'DOSE_SUMMARY.csv' for n in names],[(dose,'all_scopes')])

    atlas.close();write_json(out/'FIGURE_MANIFEST.json',inventory)
    cards=''.join('<figure><h2>'+html.escape(f['id']+' | '+f['title'])+'</h2><img src="'+f['id']+'.png" style="width:100%"><figcaption>'+html.escape(f['caption'])+'</figcaption></figure>' for f in inventory)
    (out/'index.html').write_text('<!doctype html><html><meta charset="utf-8"><title>V14.1 Paper 1 figures</title><body style="font:16px Arial;max-width:1100px;margin:auto"><h1>V14.1 Paper 1: complete measured evidence</h1><p>Every figure has editable PDF/SVG, PNG/TIFF, source CSV and provenance. Inspect at final size before submission.</p>'+cards+'</body></html>',encoding='utf-8')
    from .figure_qa import audit
    audit(out)
    return inventory
