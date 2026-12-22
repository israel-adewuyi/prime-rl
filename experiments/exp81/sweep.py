"""CPU preflight for Exp8.1. Run with uv run --offline --no-sync python -m experiments.exp81.sweep."""

import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.exp8.prepare import resolve_checkpoint, resolve_models
from experiments.exp11.sweep import captures, configs

CONFIG = tomllib.loads(Path(__file__).with_name("exp81.toml").read_text())


def model_paths(label):
    policies = CONFIG["policies"]
    return tuple(resolve_checkpoint(policies[key], offline=True)["path"] for key in (label, "base"))


def questions(source):
    import verifiers.v1 as vf
    from alphabet_sort.taskset import DATASET, SEED
    from datasets import load_dataset

    spec = CONFIG["dataset"]
    if DATASET != spec["name"] or SEED != spec["generator_seed"]:
        raise ValueError("Unexpected AlphabetSort generator")
    data = load_dataset(DATASET, split=source.env.taskset.split)
    if not data.cache_files or any(spec["revision"] not in Path(f["filename"]).parts for f in data.cache_files):
        raise ValueError("Unexpected AlphabetSort snapshot")
    tasks = {t.data.idx: t for t in vf.load_taskset(source.env.taskset).select(source.select)}
    if len(tasks) != source.select.limit or any(
        not 64 <= idx < 1088 or task.data.info["num_turns"] != 2 for idx, task in tasks.items()
    ):
        raise ValueError("Unexpected prompt selection or turn count")
    return tasks


def check():
    models = resolve_models({"checkpoints": CONFIG["policies"]}, offline=True)
    rows = list(captures(CONFIG))
    assert len({c.name for c in rows}) == len(rows) == 288
    assert sum(c.batch_size for c in rows) == 172032
    prefixes = {}
    with TemporaryDirectory() as path:
        for c in sorted(rows, key=lambda c: -c.prompt_count):
            key = c.repeat, c.prompt_count
            if key not in prefixes:
                paths = models[c.checkpoint]["path"], models["base"]["path"]
                trainer, orch, _ = configs(c, paths, Path(path), 4681, config=CONFIG)
                (source,) = orch.train.source
                assert trainer.model.seq_len == orch.seq_len == 8192 and orch.packing_strategy == "rollout"
                assert source.sampling.max_completion_tokens == 128
                prefixes[key] = list(questions(source))
            ids = prefixes[key]
            assert ids == prefixes[c.repeat, 256][: c.prompt_count]
            slots = [(idx, k) for idx in ids for k in range(c.group_size)]
            c.check_scored(ids, slots)
            assert len({c.request_seed(idx, k, t) for idx, k in slots for t in range(2)}) == 2 * c.batch_size
    print("Verified four policies, 288 captures, 172032 two-turn slots, matched prompts and seeds")


if __name__ == "__main__":
    check()
