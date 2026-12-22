"""Exp11 or Exp8.1 on one GPU. Launch with uv run --offline --no-sync python -m experiments.exp11.run."""

import argparse
import asyncio
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from .sweep import CONFIG, ROOT, captures, configs


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def completed(run, capture, sha):
    path = run / "monitors/file/metrics.jsonl"
    if not path.exists():
        return False
    row = json.loads(path.read_text())
    meta = json.loads((run / "config.json").read_text())
    if (
        meta["condition"] != asdict(capture)
        or meta["sha"] != sha
        or row["snr/all_scored/count"] != capture.batch_size
        or row["snr/nonzero_advantage/count"] != meta["active"]
        or row["snr/peak_partial_traces"] != 0
    ):
        raise ValueError(f"Invalid or unrelated result at {run}")
    return True


def worker(args, rows):
    import torch

    from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
    from prime_rl.orchestrator.batch import BatchPacker
    from prime_rl.orchestrator.clients import InferenceClient, check_inference_ready
    from prime_rl.trainer.rl.data import FixedPolicyBatch
    from prime_rl.trainer.rl.train import train
    from prime_rl.utils.config import dump_resolved_config
    from prime_rl.utils.pathing import create_attempt_dirs

    if args.experiment == "exp8.1":
        from experiments.exp81.cohort import collect
    else:
        from .cohort import collect

    launch = json.loads((args.state / "launch.json").read_text())
    paths = launch["paths"]
    trainer, orch, infer = configs(rows[0], paths, args.state, args.port, args.verify, config=args.sweep.CONFIG)
    (source,) = orch.train.source
    clients = InferenceClient(
        orch.model.client,
        paths[0],
        train_client_type="renderer",
        renderer_config=orch.renderer,
        renderer_model_name=paths[1],
    )
    with ExitStack() as stack:
        loop = stack.enter_context(asyncio.Runner())
        stack.callback(lambda: loop.run(clients.aclose()))
        loop.run(check_inference_ready(orch.model.client, paths[0]))

        def batches():
            for c in rows:
                run = args.output / c.name
                if completed(run, c, launch["sha"]):
                    continue
                start = time.monotonic()
                _, resolved, _ = configs(c, paths, args.state, args.port, args.verify, config=args.sweep.CONFIG)
                (source,) = resolved.train.source
                tasks = args.sweep.questions(source)
                run.mkdir(exist_ok=True, parents=True)
                cfg, logs = create_attempt_dirs(run)
                for role, config in (("trainer", trainer), ("orchestrator", resolved), ("inference", infer)):
                    save(cfg / (role + ".json"), dump_resolved_config(config))
                for role in ("trainer", "inference"):
                    (logs / (role + ".log")).symlink_to(os.path.relpath(args.state / (role + ".log"), logs))
                print("Generating", c.name, flush=True)
                algo = GRPOAlgorithm(source.algo, clients)
                micro, active, scores, extra = loop.run(collect(c, tasks, source, clients, algo, BatchPacker(resolved)))
                extra["time/generation_and_packing_s"] = time.monotonic() - start
                print("Packed", c.name, active, "active", len(micro), "packs", flush=True)
                if args.verify and not active:
                    raise RuntimeError("Gradient verification needs at least one active response")
                save(
                    run / "config.json",
                    dict(
                        **launch,
                        condition=asdict(c),
                        question_ids=list(tasks),
                        **scores,
                        scored_by_question=dict.fromkeys(tasks, c.group_size),
                        active=active,
                        optimizer_step=False,
                    ),
                )

                def record(metrics):
                    if metrics["snr/all_scored/count"] != c.batch_size or metrics["snr/peak_partial_traces"]:
                        raise ValueError(f"Unexpected rollout counts or unfinished traces for {c.name}")
                    metrics.update(extra)
                    metrics["memory/trainer_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
                    metrics["memory/worker_peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
                    metrics["time/capture_s"] = time.monotonic() - start
                    save(
                        run / "monitors/file/metrics.jsonl",
                        dict(step=1, time=time.time(), producer="trainer", **metrics),
                    )
                    print("Recorded", c.name, metrics, flush=True)

                yield FixedPolicyBatch(c.name, c.batch_size, active, micro, record)

        train(trainer, fixed_batches=batches())


def launch(args, rows, sha):
    from prime_rl.utils.config import dump_resolved_config
    from prime_rl.utils.process import DEFAULT_COMMON_ENV_VARS, DEFAULT_INFERENCE_ENV_VARS, ProcessGroup

    paths = args.sweep.model_paths(rows[0].checkpoint)
    workers = args.output / ".workers"
    workers.mkdir(exist_ok=True, parents=True)
    state = Path(tempfile.mkdtemp(prefix=f"{args.checkpoint}-rep{args.repeat}-", dir=workers))
    _, _, infer = configs(rows[0], paths, state, args.port, config=args.sweep.CONFIG)
    save(state / "inference.json", dump_resolved_config(infer))
    command = [sys.executable, "-Bu", "-m", "experiments.exp11.run", *sys.argv[1:], "--state", str(state)]
    engine = [str(Path(sys.executable).with_name("inference")), "@", str(state / "inference.json")]
    meta = dict(
        sha=sha,
        paths=paths,
        policy=args.sweep.CONFIG["policies"][args.checkpoint],
        trainer_command=command,
        inference_command=engine,
        gpu=args.gpu,
        versions={k: version(k) for k in ("torch", "vllm", "transformers")},
    )
    save(state / "launch.json", meta)
    print("Worker", state, meta, flush=True)
    env = dict(os.environ, **DEFAULT_COMMON_ENV_VARS)
    env.update(
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(args.port + 15000),
        RANK="0",
        WORLD_SIZE="1",
        LOCAL_RANK="0",
        LOCAL_WORLD_SIZE="1",
    )
    with ProcessGroup() as group:
        group.start("inference", engine, {**env, **DEFAULT_INFERENCE_ENV_VARS}, state / "inference.log")
        group.start("trainer", command, env, state / "trainer.log")
        group.wait("trainer")
    if not all(completed(args.output / c.name, c, sha) for c in rows):
        raise RuntimeError("Missing capture after worker exit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("exp11", "exp8.1"), default="exp11")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=4611)
    parser.add_argument("--checkpoint", choices=list(CONFIG["policies"]), required=True)
    parser.add_argument("--repeat", type=int, choices=range(1, 4), required=True)
    parser.add_argument("--only", nargs="+", help="Capture names for diagnostics")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--state", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.experiment == "exp8.1":
        from experiments.exp81 import sweep
    else:
        from . import sweep
    args.sweep = sweep
    args.output = args.output.resolve()
    if args.verify and not args.only:
        parser.error("Use --only for verification")
    if args.only and not args.output.is_relative_to(ROOT / "outputs" / f"{args.experiment}-smoke"):
        parser.error(f"Use outputs/{args.experiment}-smoke for diagnostics")
    cuda = Path(sys.prefix) / "lib/python3.12/site-packages/nvidia/cu13"
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        VLLM_NO_USAGE_STATS="1",
        WANDB_MODE="disabled",
        CUDA_HOME=str(cuda),
        PATH=f"{Path(sys.executable).parent}:{cuda}/bin:{os.environ['PATH']}",
    )
    rows = [
        c
        for c in captures(sweep.CONFIG)
        if c.checkpoint == args.checkpoint and c.repeat == args.repeat and (not args.only or c.name in args.only)
    ]
    if not rows or (args.only and len(rows) != len(args.only)):
        parser.error("Unknown or repeated diagnostic capture")
    if args.state:
        worker(args, rows)
        return
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if all(completed(args.output / c.name, c, sha) for c in rows):
        print("Already complete", args.checkpoint, args.repeat)
        return
    if version("vllm") != "0.30.0":
        raise RuntimeError("Expected Exp10 vLLM 0.30.0")
    busy = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    if busy:
        raise RuntimeError(f"GPU {args.gpu} busy: {busy}")
    launch(args, rows, sha)


if __name__ == "__main__":
    main()
