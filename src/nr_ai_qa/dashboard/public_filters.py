"""Filter recorded public evidence without fabricating missing provenance."""

MISSING = 'DATA_NOT_AVAILABLE'
STAGES = {'v242-': 'V2.4.2'}


def enrich_cases(snapshot):
    runs = {r['run_id']: r for r in snapshot.get('runs', []) if r.get('run_id')}
    rows = []
    for case in snapshot.get('cases', []):
        run_id = case.get('source_run_id') or MISSING
        run = runs.get(run_id, {})
        mode = run.get('ai_mode')
        rows.append({**case,
            'stage': next((label for prefix, label in STAGES.items() if run_id.startswith(prefix)), MISSING),
            'scenario': run.get('scenario') or MISSING,
            'model_source': str(mode).upper() if mode else MISSING,
            'execution_source': case.get('source') or MISSING,
            'evidence_id': case.get('evidence_id') or MISSING})
    return rows


def filter_cases(rows, **filters):
    names = {'run_id': 'source_run_id'}
    return [row for row in rows if all(value in (None, 'All') or row.get(names.get(key, key)) == value
                                        for key, value in filters.items())]
