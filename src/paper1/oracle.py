"""Full-target-metadata diagnostic anchors across both control and cross-domain cases."""
from pathlib import Path
import numpy as np
from .io import read,write_csv,write_json,save_npz
from .features import build
from .optimization import reference,capacity,solve_with_fallback,tv
from .metrics import bank_utility
from .experiments import load_pack,_point,cases
from .decomposition import oracle_residual_decomposition
from .permissions import verify_bank

def run_oracle(run,config):
    verify_bank(run,config)
    index=read(run/'cache/PACK_INDEX.json');rows=[];decomp_rows=[]
    feature_mode=config.get('feature_mode','coarse_RNS')
    for name in cases(run):
        if name not in index:continue
        case=config['cases'][name];panel=case['panel'];specs=config['models'][case['bank']]
        src=read(run/'datasets'/name/'Source.json.gz');target=read(run/'datasets'/name/'Eval.json.gz')
        fs=build(src,config['feature_schema'],panel,mode=feature_mode)
        ft=build(target,config['feature_schema'],panel,mode=feature_mode)
        ps={m:load_pack(run/p,areas='all',panel=panel) for m,p in index[name]['Source'].items()}
        pt={m:load_pack(run/p,areas='all',panel=panel) for m,p in index[name]['Eval'].items()}
        tasks=read(run/'tasks'/name/'TASKS.json')['tasks'];regime=config['regimes'][config['primary_regime']]
        g=ft['gt'];S=ft['blocks']['GT_S'];small=np.divide(S[:,:2].sum(1),g,out=np.zeros(len(g)),where=g>0)
        high=g>=np.median(g);small_high=small>=np.median(small)
        is_control=name in {'coco_control','aitod_control'}
        # Control cases test all 3 synthetic target tilts; cross-domain cases
        # evaluate Natural + Small_heavy + NS_interaction to describe Cal-sampling and specified-policy residual changes; no causal identification.
        tilts={'Natural':np.ones(len(g)),'NS_interaction':np.where(high==small_high,3.,1.),'Small_heavy':1.+2.*small}
        unw=np.ones(len(fs['ids']))
        V_unw=_point(ps,unw,panel)
        for scenario,tw in tilts.items():
            tw=tw/tw.mean();q=reference(ft,tw);mean=float(tw@g/tw.sum());zero=float(tw@(g==0)/tw.sum())
            cap=capacity(fs,q,regime,mean,zero);m=cap['M'];wm=m['weights'] if m['weights'] is not None else unw
            j=solve_with_fallback(fs,q,regime,mean,zero,cap['grid']['1.0']) if cap['grid'] else {'status':'common_constraints_not_achieved','weights':None,'optimal':False}
            wj=j['weights'] if j['weights'] is not None else wm;T=_point(pt,tw,panel)
            V_m=_point(ps,wm,panel);V_j=_point(ps,wj,panel)
            for method,w,V,sol in [('Unweighted',unw,V_unw,{'status':'unweighted','weights':unw,'optimal':True}),('M',wm,V_m,m),('J',wj,V_j,j)]:
                u,_=bank_utility(V,T,tasks)
                row={'case':name,'domain_type':'same_source_control' if is_control else 'cross_domain_transfer',
                     'scenario':scenario,'feature_mode':feature_mode,'method':method,'status':sol['status'],
                     'fallback':sol['weights'] is None,'optimal_solver_status':sol.get('optimal',False),
                     'TV_joint':tv(fs['blocks']['GT_joint'],w,q['GT_joint']),
                     'Gap':u['Gap'],'Regret':u['Regret'],'Score':u['Score'],
                     'CommonBias':u['CommonBias'],'CenteredRMS':u['CenteredRMS'],
                     'capacity_status':cap['status'],'full_target_metadata_used':True,
                     'uncertainty':'finite_diagnostic_point_no_fabricated_CI'}
                rows.append(row)
            dec=oracle_residual_decomposition(name,scenario,V_unw,V_m,V_j,T,tasks,specs) if m['weights'] is not None and j['weights'] is not None else {'case':name,'scenario':scenario,'diagnostic_evaluable':False,'reason':'Oracle_fit_failed_fallback_not_attributed'}
            if dec is not None:
                dec['domain_type']='same_source_control' if is_control else 'cross_domain_transfer'
                dec['feature_mode']=feature_mode
                dec['oracle_M_fallback']=m['weights'] is None
                dec['oracle_J_fallback']=j['weights'] is None
                decomp_rows.append(dec)
            save_npz(run/'diagnostics/oracle'/name/(scenario+'.npz'),M=wm,J=wj,target=tw)
    write_csv(run/'tables/oracle/ORACLE_ANCHORS.csv',rows)
    write_csv(run/'tables/oracle/ORACLE_POLICY_RESIDUALS.csv',decomp_rows)
    write_json(run/'tables/oracle/SCOPE.json',{
        'scenario_definitions':{
            'Natural':'unweighted finite Eval',
            'NS_interaction':'3x mass when above-median load and small-share indicators agree',
            'Small_heavy':'1+2*(two-smallest-scale-bin GT share)'},
        'cases_evaluated':sorted({r['case'] for r in rows}),
        'feature_mode':feature_mode,
        'all_rules_metadata_only':True,'same_protocol_as_archived_E8':False,
        'purpose':'Describe effects of using complete target metadata and residuals after specified constrained policies; no irreducibility identification.',
        'not_claimed':'independent target design, certified exact optima, or any predetermined effect direction'})
