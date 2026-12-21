"""Generate complete result text from this run's measured tables, including failures."""
from pathlib import Path
import csv
from .io import read,write_json,sha,writable


def _rows(path):
    if not path.exists():return []
    with path.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))


def build_report(run,config):
    run=Path(run);lines=['# Fixed-bank evaluation: measured results','',
        'All numerical entries below are read from this run. Missing results are reported as missing.',
        'No publication-readiness or target-population generalization claim follows from execution completion.','']
    manifest={};decisions={};count=0
    for name in sorted(config['cases']):
        root=run/'tables'/name;path=root/'MAIN_SUMMARY.csv';rows=_rows(path)
        lines.extend(['## '+name,''])
        if not rows:
            lines.extend(['Not evaluated in this execution.','']);continue
        manifest[str(path.relative_to(run))]=sha(path);count+=len(rows)
        lines.extend(['| Budget | Regime | Method | Score | Gap | Regret | Fallback fraction |',
                      '|---:|---|---|---:|---:|---:|---:|'])
        for row in rows:
            lines.append('| '+' | '.join(row.get(k,'not available') for k in
                ['budget','regime','method','Score_mean','Gap_mean','Regret_mean','fallback_fraction'])+' |')
        primary=root/'PRIMARY_DECISION.json'
        if primary.exists():
            decisions[name]=read(primary);manifest[str(primary.relative_to(run))]=sha(primary)
            lines.extend(['','Primary decision: `'+str(decisions[name].get('decision'))+'`.',
                          'Practical improvement supported: `'+str(decisions[name].get('practical_improvement_supported'))+'`.'])
        else:lines.extend(['','No primary decision is available for this case.'])
        rows=_rows(root/'PAIRED_INFERENCE.csv')
        zero=[r for r in rows if r.get('contrast_status')=='no_observed_contrast']
        lines.extend(['',f'Contrasts with no observed design-level signal: {len(zero)}.',
            'Regret and practical misselection are secondary outcomes. Zero signal is not evidence of superiority.',
            'Cal resampling is conditional on the fixed Source/CalPool/Eval and is not independent domain or training-seed replication.',''])
        cap=_rows(root/'DETECTOR_BASELINE_CAPABILITY_LEDGER.csv')
        if cap:
            states=sorted({(r.get('method'),r.get('status')) for r in cap})
            lines.append('Detection AutoEval baseline status: '+', '.join(f'{m}: {s}' for m,s in states)+'.')
            lines.extend(['PCR and BoS are declared protocol ports; unsupported models are not replaced with invented scores.',''])
        det_sum_path=root/'DETECTOR_BASELINE_SUMMARY.csv';det_sum=_rows(det_sum_path)
        if det_sum:
            manifest[str(det_sum_path.relative_to(run))]=sha(det_sum_path)
            lines.extend(['### Detection AutoEval Baselines (Shared Torchvision Subset)','',
                          '| Budget | Regime | Method | Evaluable | Score | Gap | Regret | MisSelection |',
                          '|---:|---|---|---:|---:|---:|---:|---:|'])
            for row in det_sum:
                lines.append('| '+' | '.join(row.get(k,'not available') for k in
                    ['budget','regime','method','evaluable_fraction','Score_mean','Gap_mean','Regret_mean','MisSelectionRate_mean'])+' |')
            lines.append('')
        det_pair_path=root/'DETECTOR_BASELINE_PAIRED_INFERENCE.csv';det_pair=_rows(det_pair_path)
        if det_pair:
            manifest[str(det_pair_path.relative_to(run))]=sha(det_pair_path)
            lines.extend(['#### Paired Contrasts on Shared Torchvision Subset (Secondary Holm Family)','',
                          '| Budget | Regime | Contrast | Metric | Diff | Paired-t p | Holm p | Signal |',
                          '|---:|---|---|---|---:|---:|---:|---|'])
            for row in det_pair:
                lines.append('| '+' | '.join(row.get(k,'not available') for k in
                    ['budget','regime','contrast','metric','point_difference','finite_Eval_paired_t_p_two_sided','Holm_detector_baseline_p','contrast_status'])+' |')
            lines.append('')
    if not count:raise RuntimeError('No measured result tables; refusing to fabricate a Results section')
    lines.extend(['## Discussion and limitations','',
        'Composition matching addresses the designated metadata distribution. It does not identify background false positives, conditional shift, or global AP from GT metadata alone.',
        'A lower error envelope does not establish monotonic improvement of measured error. Observed aggregation remainders are retrospective diagnostics.',
        'Source-defined near ties do not guarantee target near ties. The frozen target bank is never reselected after observing Eval AP.',
        'All baseline rows, fallback frequencies and secondary endpoints must be considered before claiming an advantage. Statistical significance alone does not establish a useful effect.',''])
    out=run/'report';out.mkdir(exist_ok=True)
    writable(out/'RESULTS_AND_DISCUSSION.md').write_text('\n'.join(lines),encoding='utf-8')
    write_json(out/'REPORT_MANIFEST.json',{'input_sha256':manifest,'primary_decisions':decisions,
        'all_available_baselines_included':True,'numerical_results_generated_from_tables':True,
        'historical_results_imported':False,'scientific_publication_acceptance_claimed':False})
    return out
