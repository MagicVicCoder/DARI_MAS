import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from dari.phase2b_evaluation import score


root = Path("outputs/native_collaboration_validation")
data = Path("data/challenging")
dataset = sys.argv[1]
output = root / "scores"
output.mkdir(exist_ok=True)
branches = {}
if dataset != "math500":
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("models/Qwen3-8B", local_files_only=True)
for method, path in (
    ("standard", root / "e3_collaboration" / f"{dataset}-standard.jsonl"),
    ("continue", root / "e1_frontier" / f"{dataset}-anchor_only.jsonl"),
):
    if path.exists():
        for row in map(json.loads, path.read_text().splitlines()):
            branches[(row["task_id"], method)] = (
                row["answer"] if dataset == "math500" else
                tokenizer.decode(row["generated_ids"], skip_special_tokens=True))
for directory in (
    root / "e1_frontier" / f"pairs-{dataset}-sectioned",
    root / "e2_delegation" / f"guided-{dataset}",
    root / "e2_delegation" / f"intent-{dataset}",
    root / "e3_collaboration" / f"controls-{dataset}",
    root / "e4_regulation" / f"followup-{dataset}",
):
    for path in sorted(directory.glob("*.json")):
        row = json.loads(path.read_text())
        answer = row["final"]
        if dataset != "math500":
            prefix = tokenizer.decode(row["prefix_ids"], skip_special_tokens=True)
            answer = prefix + row["continuation"]
        branches[(row["task_id"], row["method"])] = answer

if dataset == "math500":
    gold = {"math500:" + row["unique_id"]: row["answer"] for row in map(
        json.loads, (data / "math500-test.jsonl").read_text().splitlines())}
    rows = [
        dict(task_id=task_id, method=method, **score(dataset, answer or "", gold[task_id]))
        for (task_id, method), answer in branches.items()
    ]
else:
    jobs = []
    seen = {}
    aliases = {}
    for (task_id, method), answer in branches.items():
        text = answer or ""
        fences = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S | re.I)
        code = fences[-1] if fences else text
        signature = task_id, code
        if signature not in seen:
            seen[signature] = str(len(jobs))
            jobs.append(dict(key=seen[signature], task_id=task_id, code=code))
        aliases[(task_id, method)] = seen[signature]
    with TemporaryDirectory(dir=".work") as temporary:
        inputs = Path(temporary).resolve()
        (inputs / "jobs.json").write_text(json.dumps(jobs))
        if dataset == "humaneval":
            source = gzip.decompress((data / "humanevalplus-v0.1.10.jsonl.gz").read_bytes())
        else:
            ids = {task_id.split("/", 1)[1] for task_id, _ in branches}
            source = "".join(
                line for line in (data / "livecodebench-test6.jsonl").read_text().splitlines(keepends=True)
                if str(json.loads(line)["question_id"]) in ids
            ).encode()
        (inputs / "dataset").write_bytes(source)
        command = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                   "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                   "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                   "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                   "--chdir", "/tmp", "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin",
                   "--setenv", "PYTHONPATH", "/deps:/lcb", "--setenv", "OPENBLAS_NUM_THREADS", "1",
                   "--setenv", "HUMANEVAL_OVERRIDE_PATH", "/inputs/dataset"]
        for local, mount in [(inputs, "/inputs"), (".work/evaldeps", "/deps"),
                             (".work/lcb-pinned", "/lcb"), ("scripts/score_challenging_worker.py", "/worker.py")]:
            command.extend(["--ro-bind", str(Path(local).resolve()), mount])
        command.extend(["/usr/bin/prlimit", "--as=4294967296", "--cpu=900", "--fsize=536870912",
                        "--nproc=128", "--nofile=128", "/usr/bin/python3.10", "/worker.py", dataset])
        log = output / f"{dataset}.log"
        with log.open("w") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=3600, check=True)
        scores = {}
        for line in log.read_text(errors="replace").splitlines():
            if line.startswith("DARI_SCORE "):
                row = json.loads(line.removeprefix("DARI_SCORE "))
                scores[row.pop("key")] = row
        if len(scores) != len(jobs):
            raise ValueError(f"Received {len(scores)} of {len(jobs)} scores")
        rows = [dict(task_id=task_id, method=method, **scores[key])
                for (task_id, method), key in aliases.items()]

target = output / f"{dataset}.json"
temporary = target.with_suffix(".partial")
temporary.write_text(json.dumps(rows, indent=2, ensure_ascii=False)+"\n")
temporary.replace(target)
print(dataset, len(rows), flush=True)
