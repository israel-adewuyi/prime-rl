"""Exp9 standalone evaluator. No arguments freezes/checks tasks and dry-runs eval on CPU."""
import argparse
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")

import datasets
import verifiers.v1 as vf
from alphabet_sort.taskset import DATASET, SEED
from prime_rl.configs.eval import EvalConfig
from prime_rl.eval.resume import read_records
from prime_rl.monitors.file.traces import get_trace_stream

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TASKS = ROOT / "outputs/exp9-inputs/episodes.json"
REV = "0e40e1b9757a0ade897150fea26e9ca2205fb384"
SERVER = ROOT / ".venv/bin/vllm"
CONFIG = HERE / "eval.toml"
INFERENCE = HERE / "inference.toml"
EVAL = Path(sys.executable).with_name("eval")


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_tasks(config, *, freeze):
    source, = config.source
    data = datasets.load_dataset(DATASET, split=source.env.taskset.split)
    if SEED != 1337420 or not data.cache_files or any(REV not in Path(f["filename"]).parts for f in data.cache_files):
        raise ValueError("Expected the offline Exp5 dataset revision and generator seed")
    tasks = list(vf.load_taskset(source.env.taskset).select(source.select))
    if [t.data.idx for t in tasks] != list(range(32)) or len({t.key for t in tasks}) != 32:
        raise ValueError("Unexpected held-out task selection")
    rows = [{"idx": t.data.idx, "key": t.key, **t.data.info} for t in tasks]
    payload = dict(dataset=DATASET, revision=REV, seed=SEED, episodes=rows)
    if freeze and not TASKS.exists():
        TASKS.parent.mkdir(parents=True, exist_ok=True)
        with TASKS.open("x") as f:
            json.dump(payload, f, ensure_ascii=False)
    if json.loads(TASKS.read_text()) != payload:
        raise ValueError("Generated prompts or answers changed since the CPU freeze")
    print("Frozen episodes:", len(rows), "turns:", sum(t["num_turns"] for t in rows), digest(rows), flush=True)
    return rows


def eval_command(output, name, endpoint, served_name):
    return [str(EVAL), "@", str(CONFIG), "--output-dir", str(output), "--run.name", name,
            "--client.base-url", endpoint, "--model", served_name]


def resume_if_matching(command, run_dir, served_name):
    # PrimeRL resumes by task key, so bind the run to this model and its frozen settings first.
    resolved = run_dir / "monitors/file/eval.json"
    if resolved.exists():
        if json.loads(resolved.read_text()).get("model") != served_name:
            raise ValueError(f"Refusing to mix model identities in {run_dir}")
        command.append("--resume")
    return command


def server_command(model, tokenizer, served_name, port):
    opts = tomllib.loads(INFERENCE.read_text())["vllm"]
    cmd = [str(SERVER), "serve", str(model), "--tokenizer", str(tokenizer),
           "--served-model-name", served_name, "--host", "127.0.0.1", "--port", str(port)]
    for key, value in opts.items():
        option = key.replace("_", "-")
        if isinstance(value, bool):
            cmd.append("--" + ("" if value else "no-") + option)
        else:
            cmd.extend(["--" + option, str(value)])
    return cmd


@contextmanager
def serving(command, gpu, endpoint, served_name):
    # The evaluator stays CPU-only. Only the explicitly requested new server sees a GPU.
    with subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                                              VIRTUAL_ENV=str(SERVER.parents[1]),
                                              PATH=f"{SERVER.parent}:{os.environ['PATH']}"),
                          start_new_session=True) as process:
        try:
            opener = build_opener(ProxyHandler({}))
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"vLLM stopped during startup: {process.returncode}")
                try:
                    with opener.open(endpoint + "/models", timeout=3) as response:
                        names = {m["id"] for m in json.load(response)["data"]}
                except (URLError, TimeoutError):
                    time.sleep(2)
                    continue
                if names != {served_name}:
                    raise ValueError(f"Unexpected model IDs {names}")
                yield
                return
            raise TimeoutError("vLLM did not become ready")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def scores(run_dir, rows, repetitions):
    results = {row["key"]: [] for row in rows}
    seen = set()
    for record in read_records(get_trace_stream(run_dir)):
        ep = vf.WireEpisode.model_validate(record)
        key = ep.task.key
        if not ep.ok or ep.errors or ep.is_timeout or len(ep.traces) != 1:
            raise ValueError(f"Invalid episode for {key}")
        if key not in results or ep.id in seen:
            raise ValueError(f"Unexpected task or repeated rollout ID for {key}")
        seen.add(ep.id)
        trace, = ep.traces
        if not trace.ok or trace.errors or trace.is_timeout:
            raise ValueError(f"Invalid trace for {key}")
        responses = [m.content for m in trace.assistant_messages]
        results[key].append(dict(id=ep.id, reward=trace.reward, truncated=trace.is_truncated,
                                 turns=len(responses), response_hash=digest(responses)))
    if any(len(group) != repetitions for group in results.values()):
        raise ValueError(f"Expected {repetitions} completed rollouts for every frozen task")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--run-id")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--identity")
    parser.add_argument("--name")
    a = parser.parse_args()
    if Path(sys.prefix).resolve() != SERVER.parents[1].resolve() or not os.access(SERVER, os.X_OK):
        parser.error(f"Run Exp9 in PrimeRL's .venv with the locked vLLM installed at {SERVER}")
    vllm_version = version("vllm")
    if vllm_version != "0.30.0":
        parser.error(f"Exp9 requires vLLM 0.30.0, found {vllm_version}")
    config = EvalConfig.model_validate(tomllib.loads(CONFIG.read_text()))
    source, = config.source
    repetitions = source.group_size
    if repetitions != 4 or source.sampling.temperature != 0.8:
        raise ValueError("Expected four rollouts per task at temperature 0.8")
    if a.gpu is None:
        if any(vars(a).values()):
            parser.error("Use no arguments for CPU preparation")
        rows = check_tasks(config, freeze=True)
        print(f"{len(rows) * repetitions} rollouts at temperature {source.sampling.temperature}", flush=True)
        with tempfile.TemporaryDirectory(prefix="exp9-dry-") as out:
            cmd = eval_command(out, "cpu-check", "http://127.0.0.1:8000/v1", "exp9-dry-run")
            subprocess.run([*cmd, "--dry-run"], cwd=ROOT, check=True)
        print(f"Verified vLLM {vllm_version} at {SERVER} without starting inference")
        return
    if a.gpu < 0 or not all([a.run_id, a.model, a.tokenizer, a.identity, a.name]):
        parser.error("A complete model, tokenizer, identity, name, run ID and GPU are required")
    if not a.run_id.startswith("exp9-") or any(Path(x).name != x or x in (".","..") for x in (a.run_id, a.name)):
        parser.error("Invalid experiment or model name")
    rows = check_tasks(config, freeze=False)
    output = ROOT / "outputs" / a.run_id
    run_dir = output / a.name
    path = run_dir / "score.json"
    signature = digest([a.identity, a.tokenizer.name, rows, CONFIG.read_text(), INFERENCE.read_text(), vllm_version])
    if path.exists():
        saved = json.loads(path.read_text())
        if (signature != saved["signature"] or set(saved["episodes"]) != {r["key"] for r in rows}
                or any(len(group) != repetitions for group in saved["episodes"].values())
                or len({r["id"] for group in saved["episodes"].values() for r in group}) != len(rows) * repetitions):
            raise ValueError("Incompatible saved result")
        print("Already complete", a.name)
        return
    if not (a.model / "model.safetensors").is_file() or not (a.tokenizer / "tokenizer.json").is_file():
        raise FileNotFoundError("Missing model or base tokenizer")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}/v1"
    served_name = f"{config.model}-{signature[:20]}"
    serve = server_command(a.model, a.tokenizer, served_name, port)
    evaluate = resume_if_matching(eval_command(output, a.name, endpoint, served_name), run_dir, served_name)
    print(a.name, serve, evaluate, flush=True)
    with serving(serve, a.gpu, endpoint, served_name):
        subprocess.run(evaluate, cwd=ROOT, check=True)
    episodes = scores(run_dir, rows, repetitions)
    rollouts = [r for group in episodes.values() for r in group]
    rewards = [r["reward"] for r in rollouts]
    result = dict(signature=signature, identity=a.identity, episodes=episodes,
                  reward=sum(rewards)/len(rewards), full_credit=sum(x == 1 for x in rewards),
                  rollouts=len(rewards), truncated=sum(r["truncated"] for r in rollouts),
                  turns=sum(r["turns"] for r in rollouts),
                  serve=serve, evaluate=evaluate, vllm_version=vllm_version, prime_rl=subprocess.check_output(
                      ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    print("Scored", a.name, result["reward"], "full credit", result["full_credit"], "/", len(rewards), flush=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, sort_keys=True, allow_nan=False))
    tmp.replace(path)


if __name__ == "__main__":
    main()
