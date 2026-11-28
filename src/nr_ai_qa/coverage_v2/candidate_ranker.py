"""Transparent planning heuristic, not an estimate of defect probability."""

def rank_candidates(candidates, gaps, weights):
    by_id = {g['obligation_id']: g for g in gaps}
    ranked = []
    for c in candidates:
        parts = {'requalification': weights['requalification'] * len(c['requalify']),
                 'pairwise': weights['pairwise'] * sum(by_id[x]['coverage_type'] == 'PAIRWISE' for x in c['target_obligation_ids']),
                 'three_way': weights['three_way'] * sum(by_id[x]['coverage_type'] == 'THREE_WAY' for x in c['target_obligation_ids']),
                 'cost': -weights['gpu_second_cost'] * c['estimated_gpu_cost']}
        ranked.append(c | {'score': sum(parts.values()), 'score_components': parts,
                           'selection_reason': 'covers declared gap(s); predicted gain requires qualified GPU evidence'})
    return sorted(ranked, key=lambda x: (-x['score'], x['candidate_id']))
