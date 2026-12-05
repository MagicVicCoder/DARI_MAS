from dataclasses import replace
import json
from pathlib import Path
import sys

import torch
from dari.configuration import load_dataset
from dari.hf_backend import HuggingFaceBackend
from dari.native import NativeAction, NativeConfig, NativeRuntime

root = Path("outputs/native_collaboration_validation")
dataset = sys.argv[1]
config = json.loads((root / f"manifests/e0-{dataset}-anchor_only.json").read_text())
backend = HuggingFaceBackend.from_specs(config["backend"]["models"])
anchor = backend.handles["A"]
backend = HuggingFaceBackend({"A": anchor, "S": replace(anchor, temperature=0.7, top_p=0.95)}, share_frozen_base=True)
runtime = NativeRuntime(backend, NativeConfig(**config["native"], stages=2,
                                             specialist_budget=1024, draft_budget=256))
records = load_dataset(root / f"manifests/e0-{dataset}.jsonl")
results = []
for i, record in enumerate(records):
    state = runtime.initial(record.task, config["seed"] + i)
    while not state.termination and NativeAction("help") not in runtime.actions(state):
        state = runtime.step(state, NativeAction("continue"))
    if state.termination:
        results.append(dict(task_id=record.task.task_id, status="no_legal_help"))
        continue
    counts = []
    hook = anchor.model.register_forward_pre_hook(
        lambda model, args, kwargs: counts.append(kwargs["input_ids"].shape[-1]), with_kwargs=True)
    context = state.context_ids.copy()
    generated = state.generated_ids.copy()
    cache = backend._native_cache
    frontier = state.boundary
    runtime.frontier(state)
    runtime.objects(state)
    runtime.actions(state)
    observation_ok = not counts and state.context_ids == context and state.generated_ids == generated and backend._native_cache is cache
    helped = runtime.step(state, NativeAction("help"))
    event = helped.events[-1]
    help_forward_sizes = counts[:]
    no_request = (event["kind"] == "specialist" and len(helped.events) == len(state.events) + 1
                  and len(counts) == helped.specialist_tokens and backend._native_cache is cache
                  and helped.context_ids == context and helped.generated_ids == generated)
    aborted = runtime.step(helped, NativeAction("abort"))
    same_rng = (aborted.rng_state is state.rng_state if state.rng_state is None
                else torch.equal(aborted.rng_state, state.rng_state))
    abort_ok = (aborted.context_ids == context and aborted.generated_ids == generated
                and aborted.position_ids == state.position_ids and aborted.attention_mask == state.attention_mask
                and aborted.injections == state.injections and backend._native_cache is cache
                and same_rng and aborted.session is None and aborted.specialist_tokens > 0)
    hook.remove()
    limit = min(128, runtime.config.anchor_budget - len(generated) - aborted.specialist_tokens)
    if limit <= 0:
        raise RuntimeError("Insufficient shared budget for paired continuation")
    runtime.advance(aborted, limit)
    reference = runtime.initial(record.task, state.seed)
    while reference.position < state.position:
        reference = runtime.step(reference, NativeAction("continue"))
    assert reference.context_ids == context
    runtime.advance(reference, limit)
    checks = dict(observation=observation_ok, implicit_help=no_request, abort=abort_ok,
                  equal_continuation=aborted.generated_ids == reference.generated_ids,
                  equal_stop=aborted.termination == reference.termination,
                  cache_after_abort=aborted.events[-1]["prefill_kind"] == "incremental")
    results.append(dict(task_id=record.task.task_id, status="passed" if all(checks.values()) else "failed",
                        checks=checks, seed=state.seed, deployment=backend.deployment_identity,
                        question=record.task.question, sources=record.task.sources, prefix_ids=generated,
                        prefix=runtime.decode(generated), frontier=frontier.original_content,
                        specialist=event, specialist_forward_sizes=help_forward_sizes, continuation_cap=limit,
                        abort=aborted.events[-1], reference=reference.events[-1],
                        abort_ids=aborted.generated_ids[len(generated):], reference_ids=reference.generated_ids[len(generated):]))
    print(record.task.task_id, results[-1]["status"], flush=True)
path = root / "e0_native_consistency" / f"specialist-{dataset}.json"
tmp = path.with_suffix(".partial")
tmp.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
tmp.replace(path)
