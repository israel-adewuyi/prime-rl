"""Standalone evaluation for a single Exp10 GSM8K model using the Exp9 server and score reader."""
import argparse
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib

from prepare import CONFIG, resolve, validate

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                  VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_NO_USAGE_STATS="1")
sys.path.insert(0, str(CONFIG.parent.parent))

import verifiers.v1 as vf
from datasets import load_dataset
from exp9.evaluate import EVAL, ROOT, SERVER, digest, scores, serving
from prime_rl.utils.config import dump_resolved_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    if (not a.run_id.startswith("exp10-") or a.gpu < 0
            or any(Path(x).name != x or x in ("", ".", "..") for x in (a.run_id, a.name))):
        parser.error("Invalid Exp10 run, model name or GPU")
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    validate(cfg)
    e, d = cfg["evaluation"], cfg["dataset"]
    if version("vllm") != "0.30.0" or a.tokenizer.name != cfg["model"]["revision"]:
        raise ValueError("Unexpected vLLM or tokenizer revision")
    output = ROOT / "outputs" / a.run_id
    with TemporaryDirectory(prefix="exp10-score-") as temp:
        tmp = Path(temp)
        _, _, evaluation = resolve(cfg, a.tokenizer, tmp)
        source, = evaluation.source
        data = load_dataset(d["name"], d["config"], revision=d["revision"], split=d["eval_split"])
        if not data.cache_files or any(d["revision"] not in Path(f["filename"]).parts for f in data.cache_files):
            raise ValueError("Wrong GSM8K revision")
        rows = []
        for task in vf.load_taskset(source.env.taskset).select(source.select):
            item = task.data
            ref = data[item.idx]
            if not item.prompt.endswith(ref["question"]) or item.answer != ref["answer"].split("####")[-1].strip():
                raise ValueError("Held-out data mismatch")
            rows.append(dict(key=task.key, idx=item.idx, prompt=item.prompt, answer=item.answer))
        if len(rows) != e["questions"] or len({r["key"] for r in rows}) != len(rows):
            raise ValueError("Missing or duplicated test questions")
        signature = digest([a.identity, cfg, rows, version("vllm")])
        path = output / a.name / "score.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["signature"] != signature or saved["rollouts"] != len(rows) * e["group_size"]:
                raise ValueError("Existing scores use different weights or evaluation settings")
            return
        name = "exp10-" + signature[:20]
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        endpoint = f"http://127.0.0.1:{port}/v1"
        config = dump_resolved_config(evaluation)
        config.update(model=name, dry_run=a.dry_run, output_dir=str(tmp))
        config["client"]["base_url"] = endpoint
        config["run"].update(name=a.name, dir=a.name)
        config_path = tmp / "eval.json"
        config_path.write_text(json.dumps(config))
        cmd = [str(EVAL), "@", str(config_path)]
        engine = [str(SERVER), "serve", str(a.model), "--tokenizer", str(a.tokenizer),
                  "--served-model-name", name, "--host", "127.0.0.1", "--port", str(port)]
        options = dict(cfg["vllm"], gpu_memory_utilization=e["gpu_memory_utilization"])
        for key, value in options.items():
            flag = key.replace("_", "-")
            if isinstance(value, bool):
                engine.append("--" + ("" if value else "no-") + flag)
            else:
                engine.extend(["--" + flag, str(value)])
        print(a.name, engine, cmd, flush=True)
        if a.dry_run:
            subprocess.run([*cmd, "--dry-run"], cwd=ROOT, check=True)
            resolved = tmp / a.name / "configs/attempt_1/resolved/eval.json"
            checked = json.loads(resolved.read_text())
            if checked["model"] != name or checked["client"]["base_url"] != endpoint:
                raise ValueError("Evaluation would contact the wrong served model")
            return
        if not (a.model / "model.safetensors").is_file():
            raise FileNotFoundError(a.model)
        # Startup profiles free memory. Another engine must not release its cache
        # during that window. Scoring itself can still run concurrently.
        fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with serving(engine, a.gpu, endpoint, name):
                fcntl.flock(fd, fcntl.LOCK_UN)
                try:
                    subprocess.run(cmd, cwd=ROOT, check=True)
                finally:
                    # Keep the lock through serving.__exit__, including failure cleanup.
                    fcntl.flock(fd, fcntl.LOCK_EX)
        finally:
            os.close(fd)
        episodes = scores(tmp / a.name, rows, e["group_size"])
        flat = [r for group in episodes.values() for r in group]
        result = dict(signature=signature, identity=a.identity, episodes=episodes,
                      reward=sum(r["reward"] for r in flat) / len(flat), rollouts=len(flat),
                      full_credit=sum(r["reward"] == 1 for r in flat), turns=sum(r["turns"] for r in flat),
                      truncated=sum(r["truncated"] for r in flat), vllm_version=version("vllm"),
                      prime_rl=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
        path.parent.mkdir(parents=True, exist_ok=True)
        stage = path.with_suffix(".tmp")
        stage.write_text(json.dumps(result, sort_keys=True, allow_nan=False))
        stage.replace(path)
        print("Scored", a.name, result["full_credit"], "/", len(flat), flush=True)


if __name__ == "__main__":
    main()
