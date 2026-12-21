"""Source-only task construction, isolated from historical stage runners."""
from itertools import combinations
def build_source_only_competitive_tasks(
    model_specs: list,
    src_ap_all: dict,
    src_ap_small: dict,
    src_ap_large: dict,
    max_overall_gap_for_crossover: float = 4.5,
    source_near_tie_gap_AP: float = 1.0,
    max_near_tie_pairs: int = 32,
) -> list:
    """Deterministic source-only task constructor (reused identically for COCO->VD and VD->UAVDT)."""
    mids = [m["id"] for m in model_specs]
    by_arch = {}
    for m in model_specs:
        by_arch.setdefault(m["arch"], []).append(m["id"])

    tasks = []
    # 1. Resolution-matched cross-architecture tiers (480 / 640 / 800 / 1280)
    low_cands = [m["id"] for m in model_specs if int(m["size"]) <= 500]
    mid_cands = [m["id"] for m in model_specs if 550 <= int(m["size"]) <= 700]
    hi_cands = [m["id"] for m in model_specs if 750 <= int(m["size"]) <= 960]
    ultra_cands = [m["id"] for m in model_specs if int(m["size"]) >= 1100]
    for tid, cands in (
        ("T1_CrossArch_LowRes", low_cands),
        ("T2_CrossArch_MidRes", mid_cands),
        ("T3_CrossArch_HighRes", hi_cands),
        ("T4_CrossArch_UltraRes", ultra_cands),
    ):
        if len(cands) >= 2:
            cross=len({m['arch'] for m in model_specs if m['id'] in cands})>1
            tasks.append({'id':tid if cross else tid.replace('CrossArch','WithinArch'),
                          'type':'nominal_resolution_cross_arch' if cross else 'nominal_resolution_within_arch',
                          'candidates':sorted(cands)})

    # 2. Pairwise cross-architecture family head-to-head tasks
    arch_names = sorted(by_arch.keys())
    for a1, a2 in combinations(arch_names, 2):
        tasks.append({
            "id": f"T_PairArch_{a1}_vs_{a2}",
            "type": "cross_arch_family",
            "candidates": sorted(by_arch[a1] + by_arch[a2]),
        })

    # 3. Source-defined conditional scale-crossover competitive pairs (small vs large slope reversal!)
    crossover_idx = 1
    for m1, m2 in combinations(model_specs, 2):
        id1, id2 = m1["id"], m2["id"]
        if m1["arch"] == m2["arch"]:
            continue
        gap_all = abs(float(src_ap_all[id1]) - float(src_ap_all[id2]))
        d_small = float(src_ap_small[id1]) - float(src_ap_small[id2])
        d_large = float(src_ap_large[id1]) - float(src_ap_large[id2])
        if gap_all <= max_overall_gap_for_crossover and (d_small * d_large < -0.05):
            tasks.append({
                "id": f"T_ScaleCross_{crossover_idx:02d}_{id1}_vs_{id2}",
                "type": "source_scale_crossover_pair",
                "candidates": [id1, id2],
                "src_gap_all": round(gap_all, 4),
                "src_diff_small": round(d_small, 4),
                "src_diff_large": round(d_large, 4),
            })
            crossover_idx += 1

    # 4. Within-architecture resolution/checkpoint selection tasks (for structural comparison)
    for arch in arch_names:
        if len(by_arch[arch]) >= 2:
            tasks.append({
                "id": f"T_WithinArch_{arch}",
                "type": "within_arch",
                "candidates": sorted(by_arch[arch]),
            })
    # Decision-sensitive candidates are frozen from Source only. A near tie in
    # Source is not asserted to remain a near tie in Eval; no target reselection.
    near=[]
    for a,b in combinations(mids,2):
        gap=abs(float(src_ap_all[a])-float(src_ap_all[b]))
        if gap<=source_near_tie_gap_AP:near.append((gap,a,b))
    for gap,a,b in sorted(near)[:max_near_tie_pairs]:
        tasks.append({'id':f'T_SourceNearTie_{a}_vs_{b}','type':'source_defined_near_tie',
                      'candidates':[a,b],'source_gap_AP':gap,'Eval_used_to_define_task':False})
    return tasks
