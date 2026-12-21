"""Fixed-panel AP and distinct detector/proxy decision losses, in AP points."""
from __future__ import annotations
from itertools import combinations
import numpy as np
from scipy.stats import kendalltau

def weighted_ap(pack, weights, area='all', panel=None):
    w = np.asarray(weights, float)
    if len(w) != len(pack['image_ids']) or not np.isfinite(w).all() or (w < 0).any(): raise ValueError('Invalid image weights')
    cats = pack['category_ids'].tolist() if panel is None else list(panel)
    if not cats:return {'ap':float('nan'),'evaluable':False,'reason':'empty_fixed_panel','per_class':{}}
    values = []; per_class = {}
    for cid in cats:
        base = f'{area}__c{int(cid)}_'
        total_gt = float(pack[base+'gt'] @ w)
        if total_gt <= 0: return {'ap': float('nan'), 'evaluable': False, 'reason': f'no_positive_GT_class_{cid}', 'per_class': per_class}
        image = pack[base+'image']; positive = w[image] > 0
        tp = pack[base+'tp'][:,positive] * w[image[positive]][None,:]
        fp = pack[base+'fp'][:,positive] * w[image[positive]][None,:]
        if not tp.shape[1]: ap = 0.0
        else:
            tp = np.cumsum(tp, axis=1); fp = np.cumsum(fp, axis=1)
            recall = tp / total_gt; precision = tp / np.maximum(tp + fp, np.finfo(float).eps)
            precision = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
            samples = np.zeros((10,101), float)
            for t in range(10):
                ix = np.searchsorted(recall[t], np.linspace(0,1,101), side='left')
                good = ix < precision.shape[1]; samples[t,good] = precision[t,ix[good]]
            ap = float(samples.mean()*100)
        per_class[str(cid)] = ap; values.append(ap)
    return {'ap': float(np.mean(values)), 'evaluable': True, 'reason': 'ok', 'per_class': per_class,
            'zero_AP_is_valid_when_positive_GT_has_no_detections':True}

def bank_utility(proxy, target, tasks, tie_margin=.1):
    """Candidate list order is the frozen argmax tie order, never target-dependent."""
    out = []
    for task in tasks:
        ids = task['candidates']; v = np.array([proxy.get(k,np.nan) for k in ids]); t = np.array([target.get(k,np.nan) for k in ids])
        record = {'task': task['id'], 'task_type': task.get('type','unspecified'), 'n_candidates': len(ids)}
        if len(ids) < 2 or not np.isfinite(v).all() or not np.isfinite(t).all():
            out.append({**record, 'evaluable': False, 'reason':'missing_fixed_panel_AP'}); continue
        a,b = np.array(list(combinations(range(len(ids)),2))).T
        error = v-t; target_gap = t[a]-t[b]; proxy_gap = v[a]-v[b]
        non_ties = np.abs(target_gap)>tie_margin;proxy_sign=np.where(np.abs(proxy_gap)<=1e-10,0.,np.sign(proxy_gap)); winner = int(np.argmax(v)); best = float(t.max())
        out.append({**record,'evaluable':True,'Score':float(np.abs(error).mean()),'Gap':float(np.abs(proxy_gap-target_gap).mean()),
                    'Regret':max(0.,best-float(t[winner])),'selected_model':ids[winner], 'target_best_model':ids[int(np.argmax(t))],
                    'MisSelectionRate':float(best-float(t[winner])>tie_margin),
                    'CommonBias':float(error.mean()),'CenteredRMS':float(np.sqrt(np.mean((error-error.mean())**2))),
                    'Kendall_tau_b':float(kendalltau(v,t).statistic),
                    'NonTieFlip':float((np.sign(target_gap[non_ties])*proxy_sign[non_ties]<0).mean()) if non_ties.any() else np.nan,
                    'NonTieSignError':float((np.sign(target_gap[non_ties]) != proxy_sign[non_ties]).mean()) if non_ties.any() else np.nan,
                    'ProxyTieRate':float((np.abs(proxy_gap[non_ties])<=1e-10).mean()) if non_ties.any() else np.nan,
                    'Top1':float(abs(float(t[winner])-best)<=1e-10),
                    'TargetTop2Margin':float(np.sort(t)[-1]-np.sort(t)[-2]),
                    'SelectedTargetAP':float(t[winner]),'TargetBestAP':best,
                    'ErrorRange':float(np.ptp(error)),
                    'WinnerPairGapError':float(abs((v[int(np.argmax(t))]-v[winner])-(best-t[winner])))})
    good = [r for r in out if r['evaluable']]
    # No silent deletion of hard tasks: a MeanTask result requires every frozen task.
    summary = {'evaluable':len(good)==len(tasks) and bool(tasks), 'task_evaluable_fraction':len(good)/len(tasks) if tasks else 0.}
    for metric in ['Score','Gap','Regret','MisSelectionRate','CommonBias','CenteredRMS','Top1','TargetTop2Margin','SelectedTargetAP','TargetBestAP','ErrorRange','WinnerPairGapError']:
        vals = [r[metric] for r in good]
        summary[metric] = float(np.mean(vals)) if summary['evaluable'] else np.nan
    # Pairwise non-tie and rank metrics can be legitimately undefined on an
    # individual 2-model task whose target gap is <= tie_margin; aggregate over
    # finite tasks rather than poisoning the entire MeanTask summary with NaN,
    # and report the exact defining-task counts alongside.
    for metric, count_key in [('Kendall_tau_b','kendall_evaluable_tasks'),
                              ('NonTieFlip','nontie_evaluable_tasks'),
                              ('NonTieSignError','nontie_evaluable_tasks'),
                              ('ProxyTieRate','nontie_evaluable_tasks')]:
        finite = [r[metric] for r in good if np.isfinite(r[metric])]
        summary[count_key] = len(finite) if summary['evaluable'] else 0
        summary[metric] = float(np.mean(finite)) if (summary['evaluable'] and finite) else np.nan
    return summary, out

def group_ess(weights, groups):
    w = np.asarray(weights,float); _,inv = np.unique(np.asarray(groups,str),return_inverse=True)
    mass = np.bincount(inv,weights=w); total = mass.sum()
    return {'image_ESS':float(total**2/(w@w)) if w@w else 0., 'group_ESS':float(total**2/(mass@mass)) if mass@mass else 0.,
            'group_ESS_ratio':float(total**2/(mass@mass)/len(mass)) if mass@mass else 0., 'max_group_share':float(mass.max()/total) if total else np.nan}


def conditional_support(features,weights,cal=None,threshold=1e-8):
    """Support diagnostics; no new independent-sample or coverage guarantee."""
    if 'class_scale' not in features:return {}
    cs=features['class_scale'];w=np.asarray(weights,float);classes=cs.sum(2);groups=features['groups']
    class_mass=w@classes
    class_ess=[group_ess(w*classes[:,c],groups)['group_ESS'] for c in range(classes.shape[1])]
    positive_groups=[len(np.unique(groups[(w*classes[:,c])>threshold])) for c in range(classes.shape[1])]
    wanted=(cal['class_scale'].sum(0)>0) if cal is not None else cs.sum(0)>0
    cell_ess=[group_ess(w*cs[:,c,s],groups)['group_ESS'] for c,s in zip(*np.where(wanted))]
    return {'support_mass_threshold':threshold,'minimum_class_weighted_GT':float(np.min(class_mass)),
            'minimum_class_GT_mass_group_ESS':float(min(class_ess)),
            'minimum_class_positive_groups_above_threshold':int(min(positive_groups)),
            'minimum_referenced_class_scale_GT_mass_group_ESS':float(min(cell_ess)) if cell_ess else np.nan}

def select_policy(distances, tie_order, tolerance=1e-6):
    valid = {k:float(v) for k,v in distances.items() if np.isfinite(v)}
    if not valid: return 'Unweighted', {'status':'all_distances_undefined','tie_count':0,'range':np.nan}
    minimum=min(valid.values()); tied=[k for k in tie_order if k in valid and valid[k]-minimum<=tolerance]
    if not tied: raise ValueError('Tie order must contain all candidate identities')
    return tied[0], {'status':'ok','tie_count':len(tied),'range':max(valid.values())-minimum,'n_distinct':len(set(valid.values()))}

def proxy_losses(utilities, selected):
    if selected not in utilities or not all(np.isfinite(utilities[k][m]) for k in utilities for m in ['Gap','Regret']):
        return {'ExcessGap':np.nan,'ProxyRegret':np.nan,'evaluable':False}
    return {'ExcessGap':utilities[selected]['Gap']-min(x['Gap'] for x in utilities.values()),
            'ProxyRegret':utilities[selected]['Regret']-min(x['Regret'] for x in utilities.values()),'evaluable':True}
