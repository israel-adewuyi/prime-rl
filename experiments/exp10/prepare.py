"""Offline Exp10 preflight. No training, generation, or server startup."""

import argparse
import copy
import hashlib
import json
import os
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

CONFIG = Path(__file__).with_name("exp10.toml")


def validate(cfg):
    t, e, d = cfg["training"], cfg["evaluation"], cfg["dataset"]
    steps = cfg["checkpoints"]["steps"]
    if not steps or steps != sorted(set(steps)) or not 1 <= min(steps) <= max(steps) <= t["max_steps"]:
        raise ValueError("Choose increasing checkpoint steps within the training run")
    if t["group_size"] < 2 or t["batch_size"] % t["group_size"]:
        raise ValueError("GRPO needs groups of at least two that divide the batch size")
    if min(e["jobs"], e["questions"], e["group_size"]) < 1:
        raise ValueError("Evaluation counts must be positive")
    engine = cfg["vllm"]
    if not 0 < engine["gpu_memory_utilization"] < 1 or not 0 < e["gpu_memory_utilization"] * e["jobs"] < 1:
        raise ValueError("Leave headroom for all simultaneous evaluation engines on the shared GPU")
    if "kv_cache_memory_bytes" in engine:
        raise ValueError("An explicit KV cache size overrides utilization-based cache sizing")
    if (d["task"], d["name"], d["config"], d["train_split"], d["eval_split"]) != (
        "gsm8k", "openai/gsm8k", "main", "train", "test"
    ):
        raise ValueError("Use the official GSM8K main train and test splits")
    if not cfg["runtime"]["native_sampler"]:
        raise ValueError("ai4ui needs the native vLLM sampler for this environment")


def resolve(cfg, model_path, output):
    """Resolve Exp5's external inference layout and a separate served evaluation."""
    from prime_rl.configs.eval import EvalConfig
    from prime_rl.configs.rl import RLConfig
    from prime_rl.utils.config import dump_resolved_config

    t, e, d, rt = (cfg[k] for k in ("training", "evaluation", "dataset", "runtime"))

    def split_spec(settings, split):
        return dict(
            group_size=settings["group_size"],
            select=dict(shuffle=settings["shuffle"], seed=settings["seed"]),
            sampling=dict(temperature=settings["temperature"], max_completion_tokens=settings["max_completion_tokens"]),
            source=[dict(name=f"gsm8k-{split}", env=dict(
                taskset=dict(id=d["task"], split=split),
                agent=dict(harness=dict(id="null"), runtime=dict(type="subprocess")),
            ))],
        )

    def concurrency(n):
        return dict(min_inflight=n, initial_inflight=n, max_inflight=n)

    train = split_spec(t, d["train_split"])
    test = split_spec(e, d["eval_split"])
    test["select"]["limit"] = e["questions"]
    endpoint = "http://127.0.0.1:4000/v1"
    raw = dict(
        dashboard=False, output_dir=str(output), dry_run=True, max_steps=t["max_steps"],
        run=dict(name="exp10-gsm8k"), model=dict(name=str(model_path)),
        weight_broadcast=dict(type="filesystem", export_steps=cfg["checkpoints"]["steps"]),
        trainer=dict(
            matmul_precision=rt["matmul_precision"],
            model=dict(seq_len=t["seq_len"], attn=rt["attention"], compile="None", ac="None",
                       ac_offloading="None", optim_cpu_offload=False, cp=1, ep=1,
                       fused_lm_head_token_chunk_size=8192, fusions=dict(enabled=[])),
            optim=cfg["optimizer"], scheduler=cfg["scheduler"], loss=cfg["loss"],
        ),
        orchestrator=dict(
            batch_size=t["batch_size"], seq_len=t["seq_len"], max_off_policy_steps=t["max_off_policy_steps"],
            concurrency=dict(**concurrency(rt["train_inflight"]), admission_burst=rt["train_admission_burst"]),
            renderer=dict(name="default"), train=dict(**train, algo=cfg["algorithm"]),
            model=dict(client=dict(base_url=endpoint, admin_base_url=[endpoint])),
        ),
        inference=dict(server=dict(host="127.0.0.1", port=4000), router=None,
                       vllm=dict(**cfg["vllm"], data_parallel_rpc_port=18000)),
        rollout_transport=dict(type="zmq", port=21000), monitors=dict(file={}),
        deployment=dict(num_train_gpus=1, num_infer_gpus=1),
    )
    full = RLConfig.model_validate(copy.deepcopy(raw))
    inference = dump_resolved_config(full.inference)
    inference.update(output_dir=str(output / "inference"), dry_run=True)
    raw["inference"] = None
    raw["deployment"]["num_infer_gpus"] = 0
    rl = RLConfig.model_validate(copy.deepcopy(raw))
    evaluation = EvalConfig.model_validate(dict(
        **test, dashboard=False, dry_run=True, model="exp10-gsm8k",
        output_dir=str(output), client=dict(base_url=endpoint), concurrency=concurrency(rt["eval_inflight"]),
    ))
    if rl.trainer.weight_broadcast.export_steps != cfg["checkpoints"]["steps"] or rl.trainer.ckpt is not None:
        raise ValueError("Resolved trainer would save an unexpected set of checkpoints")
    if (rl.orchestrator.max_off_policy_steps != t["max_off_policy_steps"]
            or rl.trainer.model.seq_len != t["seq_len"] or rl.orchestrator.seq_len != t["seq_len"]
            or inference["vllm"]["gpu_memory_utilization"] != cfg["vllm"]["gpu_memory_utilization"]
            or inference["vllm"]["max_model_len"] != cfg["vllm"]["max_model_len"]):
        raise ValueError("Resolved lag, packed sequence length or vLLM settings changed")
    return rl, inference, evaluation


def check_prime(cfg, output, dry_run):
    import subprocess
    import sys

    import verifiers.v1 as vf
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from prime_rl.utils.config import dump_resolved_config
    from transformers import AutoTokenizer

    m, d = cfg["model"], cfg["dataset"]
    model = snapshot_download(m["name"], revision=m["revision"], local_files_only=True,
                              allow_patterns=["*.json", "model*.safetensors", "merges.txt", "chat_template*"])
    if not list(Path(model).glob("model*.safetensors")):
        raise FileNotFoundError("The pinned Qwen weights are missing")
    rl, inference, evaluation = resolve(cfg, model, output)
    print("Trainer steps", rl.trainer.max_steps, "exports", rl.trainer.weight_broadcast.export_steps)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    selections = []
    for stage, source, split in (
        ("training", rl.orchestrator.train.source[0], d["train_split"]),
        ("evaluation", evaluation.source[0], d["eval_split"]),
    ):
        data = load_dataset(d["name"], d["config"], revision=d["revision"], split=split)
        if not data.cache_files or any(d["revision"] not in Path(f["filename"]).parts for f in data.cache_files):
            raise ValueError("Expected the pinned GSM8K revision in the offline cache")
        if source.env.taskset.split != split:
            raise ValueError(f"Wrong split for {stage}")
        tasks = list(vf.load_taskset(source.env.taskset).select(source.select))
        count = len(data) if stage == "training" else cfg[stage]["questions"]
        if len(tasks) != count or len({t.key for t in tasks}) != count:
            raise ValueError(f"Unexpected or repeated tasks for {stage}")
        rows = []
        for task in tasks:
            x = task.data
            row = data[x.idx]
            if not x.prompt.endswith(row["question"]) or x.answer != row["answer"].split("####")[-1].strip():
                raise ValueError(f"{stage} task differs from pinned GSM8K row {x.idx}")
            rows.append((x.idx, task.key, x.prompt, x.answer))
        if not cfg[stage]["shuffle"] and [r[0] for r in rows] != list(range(count)):
            raise ValueError("Unexpected task order")
        selections.append({r[2] for r in rows})
        prompts = [tok.apply_chat_template([dict(role="user", content=r[2])], tokenize=False,
                                           add_generation_prompt=True) for r in rows]
        longest = max(map(len, tok(prompts, add_special_tokens=False)["input_ids"]))
        if longest + cfg[stage]["max_completion_tokens"] > min(cfg["vllm"]["max_model_len"], cfg["training"]["seq_len"]):
            raise ValueError(f"{stage} would exceed the token budget")
        digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
        print(stage, len(rows), "longest prompt", longest, "selection SHA256", digest, flush=True)
    if selections[0] & selections[1]:
        raise ValueError("Held-out questions overlap training")
    if dry_run:
        for command, config in (("rl", dump_resolved_config(rl)), ("inference", inference),
                                ("eval", dump_resolved_config(evaluation))):
            path = output / (command + ".json")
            path.write_text(json.dumps(config))
            exe = Path(sys.executable).with_name(command)
            result = subprocess.run([str(exe), "@", str(path), "--dry-run"], text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
            if result.returncode:
                raise RuntimeError(f"{command} dry run failed\n{result.stdout[-1600:]}")
            print(command, "dry run passed", flush=True)


def check_sweep(cfg):
    """Use actual Qwen dimensions and synthetic updates. Never read Exp9's trained weights."""
    import numpy as np
    import torch
    from experiments.exp9 import reconstruct
    from spectral_analysis.checkpoints import CheckpointRef, HFCheckpoint, target_matrices
    from spectral_analysis.cli import SELECTORS
    from spectral_analysis.config import _selector_configs
    from spectral_analysis.rank_plans import make_plan
    from spectral_analysis.spectral import Spectrum, compute_spectrum

    m, r = cfg["model"], cfg["reconstruction"]
    source = f"https://huggingface.co/{m['name']}/tree/{m['revision']}"
    base = HFCheckpoint(CheckpointRef("exp10", cfg["training"]["seed"], "initialization", 0, source))
    shapes = target_matrices(base, r["projections"])
    selectors = _selector_configs(dict(method=r["methods"], ranks=r["ranks"]))
    if len(shapes) != 168 or max(map(min, shapes.values())) != max(r["ranks"]) or 0 not in r["ranks"]:
        raise ValueError("Expected Exp9's target projections and both endpoint controls")
    simulated = [Spectrum(k, shape, np.linspace(2, 0.1, min(shape))) for k, shape in shapes.items()]

    class Sample(dict):
        def __init__(self, name, **weights):
            super().__init__(weights)
            self.provenance = {"id": name}

    delta = torch.diag(torch.tensor([5.0, 1.0, 0.5, 0.125]))
    initial = Sample("base", matrix=torch.zeros_like(delta), bias=torch.zeros(4))
    trained = Sample("trained", matrix=delta, bias=torch.ones(4))
    tiny, _ = compute_spectrum("matrix", delta)
    factors = {}
    for selector in selectors:
        def plan(spectra):
            return make_plan(spectra, checkpoint_id="trained", base_id="base", selector_config=selector,
                             select=SELECTORS[selector["method"]], provenance={"synthetic": True})

        full = plan(simulated)
        full.validate(shapes)
        if selector["method"] == "fixed":
            if any(full.ranks[k] != min(selector["rank"], *shape) for k, shape in shapes.items()):
                raise ValueError("Wrong matrix rank cap")
        small = plan([tiny])
        state = reconstruct(initial, trained, small, factors)
        expected = delta.clone()
        expected[small.ranks["matrix"]:] = 0
        torch.testing.assert_close(state["matrix"], expected)
    count = len(cfg["checkpoints"]["steps"])
    models = 1 + count * (1 + len(selectors))
    e = cfg["evaluation"]
    print(len(shapes), "Qwen matrices,", len(selectors), "synthetic variants passed,",
          models, "models planned,", models * e["questions"] * e["group_size"], "evaluation rollouts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Also run PrimeRL's config-only CLI checks")
    group.add_argument("--spectral", action="store_true", help="Check the sweep in the spectral_analysis environment")
    args = parser.parse_args()
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    validate(cfg)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
                      NVIDIA_VISIBLE_DEVICES="none", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_NO_USAGE_STATS="1")
    if args.spectral:
        check_sweep(cfg)
    else:
        with TemporaryDirectory(prefix="exp10-") as tmp:
            check_prime(cfg, Path(tmp), args.dry_run)
