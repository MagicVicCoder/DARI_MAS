from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

root = Path("outputs/native_collaboration_validation")
report = ["# Stage 2 配对结果", "",
          "代码评分从原始轨迹提取最后一个完整 Python 围栏，缺少围栏时使用原文。HumanEval 使用 EvalPlus 0.3.1 和 HumanEval+ v0.1.10。LiveCodeBench v6 使用评测提交 `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`。生成代码经 Bubblewrap 隔离执行。", "",
          "Win/Tie/Loss 以当前方法为主语。E4 通信效用采用后续 Anchor 生成 tokens 除以任务预算作为成本代理，λ 取 0 和 1。实际延迟另行记录。", ""]
case_dir = root / "cases"
case_dir.mkdir(exist_ok=True)
for dataset in ("humaneval", "math500", "livecodebench"):
    scores = defaultdict(dict)
    for row in json.loads((root / "scores" / f"{dataset}.json").read_text()):
        scores[row["method"]][row["task_id"]] = row
    report.extend([f"## {dataset}", "", "| 方法 | 正确 / 总数 |",
                   "|---|---|"])
    metrics = ("base", "plus") if dataset == "humaneval" else (("passed",) if dataset == "livecodebench" else ("reward",))
    def reward(row, key=metrics[-1]):
        return int(row[key] in (True, "pass"))

    for method, values in scores.items():
        counts = " / ".join(f"{sum(reward(row, metric) for row in values.values())}/{len(values)}"
                            for metric in metrics)
        report.append(f"| {method} | {counts} |")
    report.extend(["", "| 比较 | Win / Tie / Loss |", "|---|---|"])
    for method, control in [("F3", name) for name in ("continue", "self_repair", "internal_restart", "matched_abort")]+[("expand", "F3")]:
        diffs = [reward(scores[method][key])-reward(scores[control][key])
                 for key in scores[method].keys() & scores[control].keys()]
        report.append(f"| {method} vs {control} | {diffs.count(1)} / {diffs.count(0)} / {diffs.count(-1)} |")
    report.append("")
    traces = defaultdict(dict)
    for location in (f"e1_frontier/pairs-{dataset}-sectioned",
                     f"e2_delegation/guided-{dataset}",
                     f"e3_collaboration/controls-{dataset}",
                     f"e4_regulation/followup-{dataset}"):
        for path in (root / location).glob("*.json"):
            row = json.loads(path.read_text())
            traces[row["task_id"]][row["method"]] = row
    comm = []
    for index, (key, branches) in enumerate(sorted(traces.items())):
        submit, abort, expand = (branches[name] for name in ("F3", "matched_abort", "expand"))
        delta = reward(scores["F3"][key])-reward(scores["matched_abort"][key])
        future_cost = (len(submit["continuation_ids"])-len(abort["continuation_ids"]))/submit["budget"]
        group = "beneficial" if delta > 0 else "harmful" if delta < 0 else "neutral"
        controls = ("continue", "self_repair", "internal_restart")
        exclusive = reward(scores["F3"][key]) == 1 and all(not reward(scores[name][key]) for name in controls)
        assessment = dict(group=group, exclusive_success=exclusive, delta_reward=delta,
                          delta_q_lambda_1=delta-future_cost, future_cost_delta=future_cost,
                          expand_reward_delta=reward(scores["expand"][key])-reward(scores["F3"][key]),
                          expand_total_tokens_delta=expand["generated_tokens"]-submit["generated_tokens"])
        comm.append(assessment)
        (case_dir/f"{dataset}-{index:02d}.json").write_text(json.dumps(
            dict(task_id=key, assessment=assessment, branches=branches,
                 evaluation={method: rows[key] for method, rows in scores.items() if key in rows}),
            ensure_ascii=False, indent=2)+"\n")
    report.append("Submit 对 Abort，收益 / 持平 / 伤害为 " +
                  " / ".join(str(sum(row["group"] == group for row in comm)) for group in ("beneficial", "neutral", "harmful"))+"。")
    report.append(f"平均 ΔQ（λ=0 / 1）为 {mean(r['delta_reward'] for r in comm):.3f} / {mean(r['delta_q_lambda_1'] for r in comm):.3f}。")
    report.append(f"Expand 平均多用 {mean(r['expand_total_tokens_delta'] for r in comm):.1f} 个生成 tokens。")
    report.append("")
(root/"stage2-results.md").write_text("\n".join(report)+"\n")
