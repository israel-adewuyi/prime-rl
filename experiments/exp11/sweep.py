"""Matched Exp11 conditions and CPU checks. Run from the PrimeRL root with python -m experiments.exp11.sweep."""

import hashlib
import tomllib
from copy import deepcopy
from pathlib import Path

from experiments.exp8.sweep import Capture

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = tomllib.loads((HERE / "exp11.toml").read_text())
SWEEP = CONFIG["sweep"]


def captures(config=CONFIG):
    sweep = config["sweep"]
    for label in config["policies"]:
        seeds = zip(sweep["question_seeds"], sweep["engine_seeds"], strict=True)
        for repeat, (prompt, engine) in enumerate(seeds, 1):
            for batch in sweep["batch_sizes"]:
                settings = [(batch // k, sweep["allocation_temperature"]) for k in sweep["answers_per_question"]]
                settings += [(sweep["temperature_questions"], t) for t in sweep["temperatures"]]
                for questions, temp in dict.fromkeys(settings):
                    if batch % questions:
                        raise ValueError("Incomplete question group")
                    yield Capture(label, repeat, batch, temp, prompt, engine, questions)


def model_paths(label):
    from huggingface_hub import snapshot_download

    base = CONFIG["policies"]["base"]
    tokenizer = Path(
        snapshot_download(
            base["model"],
            revision=base["revision"],
            local_files_only=True,
            allow_patterns=["*.json", "*.jinja", "*.txt", "model*.safetensors"],
        )
    )
    if tokenizer.name != base["revision"]:
        raise ValueError("Unexpected initialization")
    ref = CONFIG["policies"][label]
    path = tokenizer if label == "base" else ROOT / ref["path"]
    if label != "base":
        with (path / "model.safetensors").open("rb") as weights:
            if hashlib.file_digest(weights, "sha256").hexdigest() != ref["sha256"]:
                raise ValueError(f"{label} differs from the Exp10 export")
        if (path / "config.json").read_bytes() != (tokenizer / "config.json").read_bytes():
            raise ValueError(f"Unexpected architecture for {label}")
    return str(path), str(tokenizer)


def configs(capture, paths, state, port, verify=False, *, config=CONFIG):
    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.configs.trainer import TrainerConfig

    model, tokenizer = paths
    trainer = deepcopy(config["trainer"])
    trainer["model"]["name"] = model
    trainer["gradient_capture"]["verify"] = verify
    trainer.update(tokenizer=dict(name=tokenizer), output_dir=state)
    orch = deepcopy(config["orchestrator"])
    orch.update(
        tokenizer=dict(name=tokenizer),
        batch_size=capture.batch_size,
        model=dict(name=model, client=dict(base_url=f"http://127.0.0.1:{port}/v1")),
    )
    orch["train"]["select"].update(seed=capture.prompt_seed, limit=capture.prompt_count)
    orch["train"]["group_size"] = capture.group_size
    orch["train"]["sampling"]["temperature"] = capture.temperature
    infer = deepcopy(config["inference"])
    infer.update(output_dir=state)
    infer["server"]["port"] = port
    infer["vllm"].update(
        model=model, tokenizer=tokenizer, seed=capture.engine_seed, data_parallel_rpc_port=port + 14000
    )
    return (
        TrainerConfig.model_validate(trainer),
        OrchestratorConfig.model_validate(orch),
        InferenceConfig.model_validate(infer),
    )


def questions(source):
    import verifiers.v1 as vf
    from datasets import load_dataset

    d = CONFIG["dataset"]
    if source.env.taskset.split != "train":
        raise ValueError("Expected GSM8K train")
    data = load_dataset(d["name"], d["config"], split="train", revision=d["revision"])
    if not data.cache_files or any(d["revision"] not in Path(f["filename"]).parts for f in data.cache_files):
        raise ValueError("Check GSM8K cache identity")
    tasks = list(vf.load_taskset(source.env.taskset).select(source.select))
    result = {t.data.idx: t for t in tasks}
    if len(tasks) != len(result) or len(result) != source.select.limit:
        raise ValueError("Unexpected question count")
    for idx, task in result.items():
        row = data[idx]
        if (
            not task.data.prompt.endswith(row["question"])
            or task.data.answer != row["answer"].split("####")[-1].strip()
        ):
            raise ValueError(f"Unexpected question or reference at index {idx}")
    return result


def check():
    from tempfile import TemporaryDirectory

    import torch
    from safetensors.torch import load_file

    from prime_rl.trainer.rl.gradient_statistics import GradientStatistics

    weights = {}
    for label in CONFIG["policies"]:
        path, tokenizer = model_paths(label)
        weights[label] = (path, tokenizer)
        tensors = load_file(Path(path) / "model.safetensors", device="cpu")
        if "lm_head.weight" in tensors and not torch.equal(
            tensors.pop("lm_head.weight"), tensors["model.embed_tokens.weight"]
        ):
            raise ValueError(f"Untied head for {label}")
        shapes = {key: t.shape for key, t in tensors.items()}
        if label == "base":
            expected = shapes
        if shapes != expected or not all(torch.isfinite(t).all() for t in tensors.values()):
            raise ValueError(f"Invalid weights for {label}")
        print(label, len(shapes), "finite tensors", flush=True)
        del tensors

    rows = list(captures())
    assert len(rows) == len({c.name for c in rows}) == 288
    assert sum(c.batch_size for c in rows) == 172032
    selected = {}
    with TemporaryDirectory() as td:
        for c in sorted(rows, key=lambda c: -c.prompt_count):
            trainer, orch, inference = configs(c, weights[c.checkpoint], Path(td), 4611)
            (source,) = orch.train.source
            assert source.group_size == c.group_size and source.sampling.temperature == c.temperature
            assert not orch.constant_trainer_batch_size and inference.router is None
            assert trainer.gradient_capture.statistics_device == "cuda" and trainer.ckpt is None
            key = c.repeat, c.prompt_count
            if key not in selected:
                selected[key] = list(questions(source))
            ids = selected[key]
            assert ids == selected[c.repeat, 256][: c.prompt_count]
            slots = [(idx, k) for idx in ids for k in range(c.group_size)]
            c.check_scored(ids, slots)
            assert len({c.request_seed(idx, k, 0) for idx, k in slots}) == c.batch_size

    empty = GradientStatistics().finalize(scored_count=4)
    assert empty["snr/all_scored/variance"] == 0 and "snr/all_scored/value" not in empty
    stats = GradientStatistics()
    for x in [1.0, 3.0]:
        stats.update({"w": torch.tensor([x])})
    result = stats.finalize(scored_count=4)
    assert result["snr/nonzero_advantage/value"] == 2 and result["snr/all_scored/value"] == 0.5
    print("Verified 288 configurations, 172032 slots, matched seeds, train questions and both SNR metrics")


if __name__ == "__main__":
    check()
