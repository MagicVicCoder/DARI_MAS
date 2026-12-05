import json
from pathlib import Path

root = Path('outputs/native_collaboration_validation/e0_native_consistency')
rows = []
for dataset in ('humaneval','math500','livecodebench'):
    paths = [root/f'{dataset}-{mode}.jsonl' for mode in ('standard','anchor_only')]
    if not all(p.is_file() for p in paths):
        continue
    standard, observed = [[json.loads(line) for line in p.read_text().splitlines()] for p in paths]
    for base, actual in zip(standard, observed, strict=True):
        assert base['task_id'] == actual['task_id']
        keys = ['prompt_ids', 'generated_ids', 'termination_reason', 'answer']
        matches = {key: base[key] == actual[key] for key in keys}
        a, b = base['generated_ids'], actual['generated_ids']
        difference = None if a == b else next(
            (i for i,(x,y) in enumerate(zip(a,b)) if x != y), min(len(a),len(b)))
        chunks = [e for e in actual['events'] if e['kind'] == 'anchor']
        cache = bool(chunks) and chunks[0]['prefill_kind'] == 'initial' and all(
            c['prefill_kind'] == 'incremental' and c['input_tokens'] == 1 for c in chunks[1:])
        forwards = sum(c['forward_calls'] for c in chunks) == len(b)
        rows.append(dict(dataset=dataset, task_id=actual['task_id'], matches=matches,
                         first_difference=difference, cache=cache, forwards=forwards,
                         passed=all(matches.values()) and cache and forwards))
(root/'comparison.json').write_text(json.dumps(rows, indent=2)+'\n')
print(f"passed {sum(r['passed'] for r in rows)} of {len(rows)} completed pairs")
