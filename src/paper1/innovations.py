"""Post-hoc decision-oriented analyses built on the frozen evaluation tables.

Three additions, all computed from outputs that already exist (no new detector inference, no Eval access in fitting):

1. selection confidence sets  - how large a candidate set is needed so that it contains the truly best detector?
2. budget-benefit curves      - how does the proxy error shrink with the Cal label budget, and how many labels
                                are needed to reach a practical error threshold?
3. UAVDT sequence attributes  - official sequence-level attributes (weather / altitude / view) as an
                                *unmatched* covariate: does composition matching also balance them?

Nothing here routes policies or touches Eval to choose anything; all outputs are retrospective diagnostics.
"""
from collections import defaultdict
from pathlib import Path
import re
import numpy as np

ATTR_NAMES = ('daylight', 'night', 'fog', 'low_alt', 'medium_alt', 'high_alt', 'front_view', 'side_view', 'bird_view', 'long_term')
ATTR_GROUPS = {'weather': (0, 1, 2), 'altitude': (3, 4, 5), 'view': (6, 7, 8)}
SEQ = re.compile(r'(M\d{4})')


# --------------------------------------------------------------------------- selection confidence sets
def selection_confidence_sets(per_model_rows, alphas=(0.1, 0.2), tolerances=(0.0, 0.5, 1.0)):
    """Selection-frequency confidence sets and tolerance sets per (case,budget,regime,method).

    Rows need: case,budget,regime,rep,method,model,proxy_AP,target_AP.
    * frequency set: smallest set of models, ordered by how often a model is the proxy argmax over Cal designs,
      whose cumulative frequency >= 1-alpha.  Its coverage is the share of designs... evaluated at the *true* best
      model (target argmax): contained / not contained.
    * tolerance set: per design, models whose proxy AP is within `tol` AP of the proxy best; reports the
      share of designs whose set contains a target-optimal model, and its mean size.
    """
    groups = defaultdict(lambda: defaultdict(dict))
    target = {}
    for r in per_model_rows:
        key = (r['case'], r['budget'], r['regime'], r['method'])
        p = r['proxy_AP']
        if p is None or not np.isfinite(float(p)):
            continue
        groups[key][int(r['rep'])][r['model']] = float(p)
        target[(key[0], r['model'])] = float(r['target_AP'])
    out = []
    for key, reps in groups.items():
        case = key[0]
        models = sorted({m for d in reps.values() for m in d})
        if len(models) < 2 or any(len(d) != len(models) for d in reps.values()):
            continue
        tvals = np.array([target[(case, m)] for m in models])
        best_true = {models[i] for i in np.flatnonzero(tvals >= tvals.max() - 1e-12)}
        P = np.array([[reps[r][m] for m in models] for r in sorted(reps)])
        winners = P.argmax(1)
        freq = np.bincount(winners, minlength=len(models)) / len(winners)
        order = np.argsort(-freq, kind='stable')
        for alpha in alphas:
            cum = np.cumsum(freq[order])
            k = int(np.searchsorted(cum, 1 - alpha - 1e-12) + 1)
            chosen = {models[i] for i in order[:k]}
            out.append({'case': key[0], 'budget': key[1], 'regime': key[2], 'method': key[3], 'set_type': 'empirical_selection_frequency',
                        'alpha': alpha, 'tolerance_AP': np.nan, 'n_designs': len(winners), 'n_models': len(models),
                        'mean_set_size': float(k), 'contains_true_best_on_fixed_eval': bool(chosen & best_true),
                        'contains_true_best': bool(chosen & best_true),
                        'coverage': float(bool(chosen & best_true)), 'top1_frequency': float(freq.max()),
                        'scope': 'single_fixed_eval_empirical_candidate_set_no_cross_domain_coverage_guarantee'})
        for tol in tolerances:
            hit = size = 0.0
            for row in P:
                members = {models[i] for i in np.flatnonzero(row >= row.max() - tol - 1e-12)}
                hit += bool(members & best_true)
                size += len(members)
            out.append({'case': key[0], 'budget': key[1], 'regime': key[2], 'method': key[3], 'set_type': 'empirical_proxy_tolerance',
                        'alpha': np.nan, 'tolerance_AP': tol, 'n_designs': len(P), 'n_models': len(models),
                        'mean_set_size': size / len(P), 'contains_true_best_on_fixed_eval': np.nan,
                        'contains_true_best': np.nan,
                        'coverage': hit / len(P), 'top1_frequency': float(freq.max()),
                        'scope': 'single_fixed_eval_empirical_candidate_set_no_cross_domain_coverage_guarantee'})
    return out


# --------------------------------------------------------------------------- budget-benefit curve
def budget_benefit_curves(utility_rows, metric='Gap', threshold=0.1, n_boot=400, seed=0):
    """Fit mean |metric| ~ a * B^-b per (case,regime,method) by log-log least squares.

    Uses paired rep-level cluster bootstrap across all budgets simultaneously so prefix-coupled designs from
    the same replicate are resampled together. Returns fitted exponent, required budget for `threshold`, and
    a paired bootstrap interval. A required budget outside the observed range is flagged as extrapolated.
    If the error does not decrease with B (b <= 0) no budget is reported.
    """
    cells = defaultdict(lambda: defaultdict(dict))
    fallback_idx = defaultdict(int)
    for r in utility_rows:
        v = r.get(metric)
        if v is None or not np.isfinite(float(v)):
            continue
        ckey = (r['case'], r['regime'], r['method'])
        b = int(r['budget'])
        if 'rep' in r and r['rep'] is not None:
            rep_id = int(r['rep'])
        else:
            rep_id = fallback_idx[(ckey, b)]
            fallback_idx[(ckey, b)] += 1
        cells[ckey][rep_id][b] = abs(float(v))
    rng = np.random.default_rng(seed)

    def fit(means, budgets):
        x = np.log(budgets)
        y = np.log(np.maximum(means, 1e-9))
        slope, intercept = np.polyfit(x, y, 1)
        return -slope, np.exp(intercept)

    def need(b, a):
        return (a / threshold) ** (1.0 / b) if b > 1e-9 else np.nan

    out = []
    for (case, regime, method), by_rep in cells.items():
        all_budgets = sorted({b for d in by_rep.values() for b in d})
        if len(all_budgets) < 3:
            continue
        budgets = np.array(all_budgets, float)
        paired_reps = sorted(rep for rep, d in by_rep.items() if all(b in d for b in all_budgets))
        if len(paired_reps) < 2:
            continue
        mat = np.array([[by_rep[rep][b] for b in all_budgets] for rep in paired_reps], float)
        means = mat.mean(axis=0)
        b, a = fit(means, budgets)
        need_b = need(b, a)
        boots = []
        n_rep = len(paired_reps)
        for _ in range(n_boot):
            idx = rng.integers(0, n_rep, size=n_rep)
            m = mat[idx].mean(axis=0)
            bb_, aa_ = fit(m, budgets)
            boots.append(need(bb_, aa_))
        boots = np.array(boots, float)
        fin = boots[np.isfinite(boots)]
        out.append({'case': case, 'regime': regime, 'method': method, 'metric': metric, 'threshold_AP': threshold,
                    'n_paired_reps': n_rep, 'bootstrap_scheme': 'paired_rep_cluster_across_budgets',
                    'budgets': ';'.join(str(int(x)) for x in budgets), 'mean_abs_error': ';'.join(f'{x:.4f}' for x in means),
                    'decay_exponent': float(b), 'scale_a': float(a),
                    'required_budget': float(need_b) if np.isfinite(need_b) else np.nan,
                    'required_budget_lo': float(np.percentile(fin, 2.5)) if len(fin) > 20 else np.nan,
                    'required_budget_hi': float(np.percentile(fin, 97.5)) if len(fin) > 20 else np.nan,
                    'bootstrap_finite_share': float(len(fin) / len(boots)),
                    'extrapolated': bool(np.isfinite(need_b) and (need_b < budgets.min() or need_b > budgets.max())),
                    'already_below_threshold': bool(means.min() <= threshold),
                    'scope': 'descriptive_power_law_fit_over_paired_design_replicates_not_a_guarantee'})
    return out


# --------------------------------------------------------------------------- UAVDT sequence attributes
def load_uavdt_attributes(root):
    """Read official sequence-level attributes: {M0101: {name: 0/1}}. Tolerates stray spaces in file names."""
    base = Path(root) / 'UAVDT/source_official_motd/M_attr'
    attrs = {}
    for split in ('train', 'test'):
        for p in sorted((base / split).glob('*_attr.txt')):
            m = SEQ.search(p.name)
            if not m:
                continue
            text = p.read_text(encoding='utf-8-sig', errors='ignore').strip().splitlines()
            vals = [int(float(v)) for v in text[0].replace(' ', '').split(',') if v != ''] if text else []
            if len(vals) != len(ATTR_NAMES):
                raise ValueError(f'Malformed UAVDT attribute file {p.name}: {len(vals)} values')
            attrs[m.group(1)] = dict(zip(ATTR_NAMES, vals))
    return attrs


def attribute_category(attrs):
    """Collapse one-hot triplets to categorical codes. Multi-flag sequences keep all flags ('front_view+side_view');
    sequences with no flag are 'none'. Nothing is dropped or guessed."""
    out = {}
    for seq, a in attrs.items():
        row = {}
        for group, idx in ATTR_GROUPS.items():
            on = [ATTR_NAMES[i] for i in idx if a[ATTR_NAMES[i]]]
            row[group] = '+'.join(on) if on else 'none'
        row['long_term'] = 'long_term' if a['long_term'] else 'short_term'
        out[seq] = row
    return out


def image_sequence(file_name):
    m = SEQ.search(Path(str(file_name)).name)
    return m.group(1) if m else None


class AttributeBalancer:
    """Vectorised TV between a weighted Source and a Cal subset on UAVDT sequence attributes.

    Build once per Source image list; each call is a few bincounts. Missing sequences are their own category,
    so lack of coverage shows up as TV instead of being hidden.
    """
    GROUPS = ('weather', 'altitude', 'view', 'long_term')

    def __init__(self, source_images, categories):
        self.categories = categories
        self.vocab = {}
        self.source_codes = {g: self._codes(source_images, g) for g in self.GROUPS}
        self.lookup = {int(im['id']): i for i, im in enumerate(source_images)}

    def _codes(self, images, group):
        codes = np.empty(len(images), int)
        for i, im in enumerate(images):
            label = self.categories.get(image_sequence(im['file_name']), {}).get(group, 'missing')
            codes[i] = self.vocab.setdefault((group, label), len(self.vocab))
        return codes

    def rows(self, weights, reference_images):
        w = np.ones(len(next(iter(self.source_codes.values())))) if weights is None else np.asarray(weights, float)
        out = []
        for g in self.GROUPS:
            ref = self._codes(reference_images, g)
            n = len(self.vocab)
            a = np.bincount(self.source_codes[g], weights=w, minlength=n)
            b = np.bincount(ref, minlength=n).astype(float)
            a = a / a.sum() if a.sum() else a
            b = b / b.sum() if b.sum() else b
            mask = [k for k in range(n) if self._key(k)[0] == g]
            out.append({'attribute': g, 'TV': float(np.abs(a[mask] - b[mask]).sum() / 2),
                        'categories': ';'.join(self._key(k)[1] for k in mask),
                        'weighted_source_share': ';'.join(f'{a[k]:.4f}' for k in mask),
                        'reference_share': ';'.join(f'{b[k]:.4f}' for k in mask)})
        return out

    def _key(self, code):
        if not hasattr(self, '_inv') or len(self._inv) != len(self.vocab):
            self._inv = {v: k for k, v in self.vocab.items()}
        return self._inv[code]

# --------------------------------------------------------------------------- orchestration
def write_innovation_tables(out, case, per_model_rows, utility_rows, config):
    """Called after the main case tables are written. Pure post-processing of in-memory rows."""
    from .io import write_csv
    cfg = config.get('innovations', {})
    if not cfg.get('enabled', True):
        return
    write_csv(out / 'SELECTION_CONFIDENCE_SETS.csv',
              selection_confidence_sets(per_model_rows, tuple(cfg.get('alphas', (0.1, 0.2))), tuple(cfg.get('tolerances_AP', (0.0, 0.5, 1.0)))))
    write_csv(out / 'BUDGET_BENEFIT_CURVES.csv',
              budget_benefit_curves(utility_rows, 'Gap', float(cfg.get('practical_threshold_AP', 0.1)), seed=int(config.get('seed', 0)) + 3))
