"""Build paired Frontier inputs from frozen Anchor-only trajectories."""
import ast
import json
from pathlib import Path
import re
import time

from transformers import AutoTokenizer

ROOT = Path("outputs/native_collaboration_validation")
MARKERS = re.compile(r"```|\$\$|\\\[|\\\]|\\\(|\\\)|(?<!\\)\$|`|[()\[\]{}]|\n[ \t]*\n|[.!?](?=\s|$)")
MARKDOWN = re.compile(r"```(?:python|py)?[^\S\n]*\n(.*?)```", re.S | re.I)
OPEN = {"(": ")", "[": "]", "{": "}", "$": "$", "$$": "$$", r"\[": r"\]", r"\(": r"\)", "`": "`", "```": "```"}
CLOSE = set(OPEN.values())
OPAQUE = {"```", "`", "$", "$$", r"\]", r"\)"}


def boundaries(text):
    ends = [0]
    stack = []
    for match in MARKERS.finditer(text):
        token = match[0]
        if stack and stack[-1] in OPAQUE:
            if token != stack[-1]:
                continue
            stack.pop()
            if not stack and token == "```":
                block = MARKDOWN.search(text[ends[-1]:match.end()])
                if block is not None:
                    try:
                        ast.parse(block[1])
                    except SyntaxError:
                        continue
                ends.append(match.end())
            elif not stack and token != "`":
                ends.append(match.end())
        elif stack and token == stack[-1]:
            stack.pop()
        elif token in OPEN:
            stack.append(OPEN[token])
        elif token in CLOSE:
            continue
        elif not stack:
            if token == "." and re.search(r"(?:\b[A-Z]|\b(?:e\.g|i\.e|etc|vs|Dr|Mr))\.$", text[:match.end()]):
                continue
            ends.append(match.end())
    return ends, not stack


def encoding_boundaries(tokenizer, ids):
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    positions = {}
    for i in range(len(ids)+1):
        decoded = tokenizer.decode(ids[:i], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if text.startswith(decoded):
            positions[len(decoded)] = i
    return text, positions


def build(tokenizer, trace):
    started = time.perf_counter()
    ids = trace["generated_ids"]
    text, positions = encoding_boundaries(tokenizer, ids)
    ends, _ = boundaries(text)
    cuts = {0}
    for end in ends:
        for offset in range(end, len(text)+1):
            if offset in positions:
                cuts.add(positions[offset])
            if offset == len(text) or not text[offset].isspace():
                break
    cuts = sorted(cuts)
    opportunities = []
    snapshot = None
    for checkpoint in range(256, len(ids), 256):
        found = None
        for end in cuts:
            if end < checkpoint or end >= len(ids) or end > checkpoint+64:
                continue
            starts = [start for start in cuts if 32 <= end-start <= 512]
            if starts:
                start = max(starts)
                previous = [offset for offset in cuts if 0 < start-offset <= 128]
                supporting = min(previous, default=start)
                found = (start, end, supporting)
                break
        opportunities.append(dict(checkpoint=checkpoint, f1=True,
                                  f2=found is not None, f3=found is not None,
                                  waiting=found[1]-checkpoint if found else 0))
        if found and snapshot is None:
            start, end, supporting = found
            snapshot = dict(position=end, prefix_ids=ids[:end], prompt_ids=trace["prompt_ids"],
                            frontier=dict(F1=[end-256,end], F2=[start,end], F3=[start,end]),
                            supporting=dict(F1=[end-256,end-256],F2=[start,start],F3=[supporting,start]),
                            f1_possible_truncation=(end-256 not in cuts))
    return dict(task_id=trace["task_id"], opportunities=opportunities, snapshot=snapshot,
                state_ms=(time.perf_counter()-started)*1000)


def main():
    tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-8B", local_files_only=True)
    out = ROOT / "e1_frontier"
    for source in sorted(out.glob("*-anchor_only.jsonl")):
        rows = [build(tokenizer, json.loads(line)) for line in source.read_text().splitlines()]
        (out / source.name.replace("-anchor_only", "-snapshots")).write_text(
            "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows))
        count = sum(len(r["opportunities"]) for r in rows)
        valid = sum(o["f2"] for r in rows for o in r["opportunities"])
        print(source.name, len(rows), sum(r["snapshot"] is not None for r in rows), valid, count, flush=True)


if __name__ == "__main__":
    main()
