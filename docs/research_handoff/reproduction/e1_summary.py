from collections import Counter
import json
from pathlib import Path

from dari.phase2b_evaluation import score

out = Path("outputs/native_collaboration_validation/e1_frontier")
labels = {
    "math500:" + row["unique_id"]: row["answer"]
    for row in map(json.loads, Path("data/challenging/math500-test.jsonl").read_text().splitlines())
}
summary = {}
for dataset in ("humaneval", "math500", "livecodebench"):
    rows = [json.loads(p.read_text()) for p in sorted((out / f"pairs-{dataset}-sectioned").glob("*.json"))]
    base = {r["task_id"]: r for r in map(json.loads, (out / f"{dataset}-anchor_only.jsonl").read_text().splitlines())}
    snapshots = list(map(json.loads, (out / f"{dataset}-snapshots.jsonl").open()))
    legal = sum(bool(r["snapshot"]) for r in snapshots)
    stat = dict(expected_branches=3*legal, complete_branches=len(rows), methods={})
    for method in ("F1", "F2", "F3"):
        selected = [r for r in rows if r["method"] == method]
        n = len(selected)
        if not n:
            continue
        data = dict(count=n, decisions=dict(Counter(r["decision"] for r in selected)))
        for field in ("frontier_tokens", "supporting_tokens", "generated_tokens", "e2e_ms", "peak_gpu_bytes"):
            data["mean_"+field] = sum(r[field] for r in selected)/n
        if dataset == "math500":
            cases = []
            for r in selected:
                key = r["task_id"]
                target = labels[key]
                baseline = score(dataset, base[key]["answer"] or "", target)
                paired = score(dataset, r["final"] or "", target)
                cases.append(dict(task_id=key, baseline=baseline, branch=paired))
            data["cases"] = cases
            data["reward"] = sum(c["branch"]["reward"] for c in cases)
            data["baseline_reward"] = sum(c["baseline"]["reward"] for c in cases)
        stat["methods"][method] = data
    summary[dataset] = stat
tmp = out / "sectioned-summary.partial"
tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n")
tmp.replace(out / "sectioned-summary.json")
