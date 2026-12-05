"""Generate same-prefix Frontier ablation branches with a shared token budget."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import torch
from dari.configuration import load_dataset
from dari.hf_backend import HuggingFaceBackend
from dari.native import NativeAction, NativeConfig, NativeRuntime, NativeState, ReasoningObject, Session
from dari.backends import GenerationRequest

root = Path("outputs/native_collaboration_validation")
dataset = sys.argv[1]
out = root / "e1_frontier"
config = json.loads((root / f"manifests/e0-{dataset}-anchor_only.json").read_text())
backend = HuggingFaceBackend.from_specs(config["backend"]["models"])
anchor = backend.handles["A"]
backend = HuggingFaceBackend(
    {"A": anchor, "S": replace(anchor, temperature=0.7, top_p=0.95)},
    share_frozen_base=True,
)
base_config = NativeConfig(**config["native"], stages=1, specialist_budget=512, draft_budget=256)
tasks = load_dataset(root / f"manifests/stage2-{dataset}.jsonl")
snapshots = [json.loads(line) for line in (out / f"{dataset}-snapshots.jsonl").read_text().splitlines()]
condition = sys.argv[2] if len(sys.argv) > 2 else "frontier"
guided = condition == "guided"
intent = condition == "intent"
controls = condition in {"controls", "followup"}
if guided:
    base_config = replace(base_config, delegation_mode="controller_guided")
    out = root / "e2_delegation"
    out.mkdir(exist_ok=True)
if intent:
    base_config = replace(base_config, delegation_mode="native_intent")
if intent or controls:
    out = root / ("e2_delegation" if intent else "e4_regulation" if condition == "followup" else "e3_collaboration")
    out.mkdir(exist_ok=True)
folder = out / (f"{condition}-{dataset}" if guided or intent or controls else f"pairs-{dataset}-sectioned")
folder.mkdir(exist_ok=True)

for i, (record, row) in enumerate(zip(tasks, snapshots, strict=True)):
    assert record.task.task_id == row["task_id"]
    if not row["snapshot"]:
        continue
    snap = row["snapshot"]
    prefix = snap["prefix_ids"]
    prompt = snap["prompt_ids"]
    checkpoint = len(prompt) + len(prefix)
    seed = config["seed"] + i
    methods = {"guided": ("advance", "verify"), "intent": ("native_intent",),
               "controls": ("self_repair", "matched_abort"),
               "followup": ("internal_restart", "expand")}
    for method in methods.get(condition, ("F1", "F2", "F3")):
        target = folder / f"{i:02d}-{method}.json"
        if target.exists():
            continue
        frontier_method = "F3" if guided or intent or controls else method
        start, end = snap["frontier"][frontier_method]
        support_start, support_end = snap["supporting"][frontier_method]
        assert support_end == start and end == len(prefix)
        remaining = base_config.anchor_budget - len(prefix)
        if remaining < 257:
            continue
        cap = min(512, remaining - 256)
        cfg = replace(base_config, supporting_tokens=start-support_start,
                      stage_budget=cap)
        runtime = NativeRuntime(backend, cfg)
        backend.native_reset_cache()
        state = NativeState(record.task, prompt, prompt + prefix, seed,
                            generated_ids=prefix.copy(),
                            reasoning_spans=[(len(prompt), checkpoint)])
        state.boundary = ReasoningObject(
            "current_frontier", (len(prompt)+start, checkpoint),
            runtime.decode(prefix[start:end]),
            completion_status="unknown" if method == "F1" else "complete",
            boundary_status="fixed_window" if method == "F1" else "safe")
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        help_action = NativeAction("help", "current_frontier", method) if guided else NativeAction("help")
        if intent or controls:
            source = root / "e1_frontier" / f"pairs-{dataset}-sectioned" / f"{i:02d}-F3.json"
            prior = json.loads(source.read_text())
            if intent and runtime.assistance(state, help_action).fallback_reason:
                result = {**prior, "method": method, "fallback_reason": "no_current_explicit_open_issue",
                          "reused_branch": str(source)}
                target.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
                continue
            if condition == "followup":
                final = state
                if method == "expand":
                    if prior["decision"] != "submit":
                        continue
                    spent = prior["specialist"]["usage"]["output_tokens"]
                    expansion_cap = min(512, remaining - spent - 256)
                    if expansion_cap <= 0:
                        continue
                    runtime.config = replace(cfg, stages=2, stage_budget=expansion_cap,
                                             specialist_budget=spent+expansion_cap)
                    state.specialist_tokens = spent
                    state.session = Session(runtime.assistance(state, help_action),
                                            history=prior["private_history"], draft=prior["draft"], stages=1)
                    state.events.append(prior["specialist"])
                    final = runtime.step(state, NativeAction("expand"))
                    spent = final.specialist_tokens
                    action = NativeAction("submit") if NativeAction("submit") in runtime.actions(final) else NativeAction("abort")
                    final = runtime.step(final, action)
                else:
                    prompt_text = ("Solve this task independently. Give a concise solution for another reasoner to integrate.\n\n"
                                   + record.task.question + "\n\n" + json.dumps(record.task.sources, ensure_ascii=False))
                    request = GenerationRequest("S", "internal_restart", prompt_text, cap, 0, seed=seed)
                    restart = backend.generate(request)
                    spent = restart.usage.output_tokens
                    output_ids = backend.native_encode("S", restart.text)[:cfg.draft_budget]
                    delivered = runtime.decode(output_ids)
                    if delivered.strip():
                        runtime.inject(final, "External assistance", delivered)
                    final.events.append(dict(kind="internal_restart", prompt=prompt_text, output=restart.text,
                                             delivered=delivered, usage=vars(restart.usage), ms=restart.latency_ms))
                runtime.config = replace(cfg, anchor_budget=cfg.anchor_budget-spent)
                while not final.termination:
                    runtime.advance(final, cfg.checkpoint_interval)
                result = dict(task_id=record.task.task_id, method=method, seed=seed, prefix_ids=prefix,
                              final=final.candidate, stop=final.termination, events=final.events,
                              continuation=runtime.decode(final.generated_ids[len(prefix):]),
                              continuation_ids=final.generated_ids[len(prefix):], injections=final.injections,
                              generated_tokens=len(final.generated_ids)+spent, budget=cfg.anchor_budget,
                              assistance_tokens=spent, paired_branch=str(source),
                              e2e_ms=1000*(time.perf_counter()-started),
                              peak_gpu_bytes=torch.cuda.max_memory_allocated())
                partial = target.with_suffix(".partial")
                partial.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
                partial.replace(target)
                print(record.task.task_id, method, result["generated_tokens"], flush=True)
                continue
            if controls:
                action = NativeAction("self_repair") if method == "self_repair" else NativeAction("continue")
                final = runtime.step(state, action) if method == "self_repair" else state
                spent = prior["specialist"]["usage"]["output_tokens"] if method == "matched_abort" else 0
                runtime.config = replace(cfg, anchor_budget=cfg.anchor_budget-spent)
                while not final.termination:
                    runtime.advance(final, cfg.checkpoint_interval)
                result = dict(task_id=record.task.task_id, method=method, seed=seed, prefix_ids=prefix,
                              final=final.candidate, stop=final.termination, events=final.events,
                              continuation=runtime.decode(final.generated_ids[len(prefix):]),
                              continuation_ids=final.generated_ids[len(prefix):], injections=final.injections,
                              generated_tokens=len(final.generated_ids)+spent, budget=cfg.anchor_budget,
                              sunk_specialist_tokens=spent, paired_branch=str(source),
                              e2e_ms=1000*(time.perf_counter()-started),
                              peak_gpu_bytes=torch.cuda.max_memory_allocated())
                partial = target.with_suffix(".partial")
                partial.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
                partial.replace(target)
                print(record.task.task_id, method, result["generated_tokens"], flush=True)
                continue
        helped = runtime.step(state, help_action)
        session = helped.session
        action = NativeAction("submit") if NativeAction("submit") in runtime.actions(helped) else NativeAction("abort")
        final = runtime.step(helped, action)
        runtime.config = replace(cfg, anchor_budget=cfg.anchor_budget-helped.specialist_tokens)
        while not final.termination:
            runtime.advance(final, cfg.checkpoint_interval)
        torch.cuda.synchronize()
        result = dict(task_id=record.task.task_id, seed=seed, method=method, question=record.task.question,
                      sources=record.task.sources, prefix_ids=prefix, prefix=runtime.decode(prefix),
                      frontier=state.boundary.original_content,
                      frontier_tokens=end-start, supporting_context=session.task.supporting_context,
                      supporting_tokens=start-support_start, specialist=helped.events[-1],
                      private_history=session.history, draft=session.draft, decision=action.kind,
                      final=final.candidate, stop=final.termination,
                      continuation=runtime.decode(final.generated_ids[len(prefix):]),
                      continuation_ids=final.generated_ids[len(prefix):], injections=final.injections,
                      events=final.events, budget=cfg.anchor_budget,
                      generated_tokens=len(final.generated_ids)+helped.specialist_tokens,
                      e2e_ms=1000*(time.perf_counter()-started),
                      peak_gpu_bytes=torch.cuda.max_memory_allocated())
        assert result["generated_tokens"] <= cfg.anchor_budget
        partial = target.with_suffix(".partial")
        partial.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
        partial.replace(target)
        print(record.task.task_id, method, action.kind, result["generated_tokens"], flush=True)
