"""Run the approved GSM8K training job and then the Exp9-format sweep on one GPU."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import tomllib

from prepare import CONFIG, resolve, validate

ROOT = CONFIG.parents[2]
SPECTRAL = ROOT.parent / "spectral_analysis"


def check_free(gpu):
    pids = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    ).strip()
    if pids:
        raise RuntimeError(f"GPU {gpu} busy ({pids}). No new workload launched.")


def train(cfg, out, gpu, dry):
    from huggingface_hub import snapshot_download
    from prime_rl.utils.config import dump_resolved_config
    from prime_rl.utils.process import DEFAULT_COMMON_ENV_VARS, DEFAULT_INFERENCE_ENV_VARS, ProcessGroup

    model = snapshot_download(cfg["model"]["name"], revision=cfg["model"]["revision"], local_files_only=True,
                              allow_patterns=["*.json", "model*.safetensors", "merges.txt", "chat_template*"])
    rl, infer, _ = resolve(cfg, model, out)
    if (rl.trainer.max_steps != cfg["training"]["max_steps"] or rl.orchestrator.max_steps != rl.trainer.max_steps
            or infer["router"] is not None or rl.orchestrator.train.source[0].env.taskset.split != "train"):
        raise ValueError("Unexpected resolved training configuration")
    print("Steps", rl.trainer.max_steps, "exports", rl.trainer.weight_broadcast.export_steps,
          "pack", rl.trainer.model.seq_len, "lag", rl.orchestrator.max_off_policy_steps,
          "vLLM", infer["vllm"]["gpu_memory_utilization"], flush=True)
    env = {**os.environ, **DEFAULT_COMMON_ENV_VARS, "CUDA_VISIBLE_DEVICES": "" if dry else str(gpu)}
    with TemporaryDirectory(prefix="exp10-launch-") as td:
        cmds = {}
        for name, config in (("inference", infer), ("rl", dump_resolved_config(rl))):
            config["dry_run"] = dry
            path = Path(td) / f"{name}.json"
            path.write_text(json.dumps(config))
            cmds[name] = [str(Path(sys.executable).with_name(name)), "@", str(path)]
            print("command", *cmds[name], flush=True)
        if dry:
            for cmd in cmds.values():
                subprocess.run([*cmd, "--dry-run"], env=env, check=True)
            return
        check_free(gpu)
        out.mkdir(parents=True, exist_ok=False)
        with ProcessGroup() as jobs:
            jobs.start("inference", cmds["inference"], {**env, **DEFAULT_INFERENCE_ENV_VARS}, out / "inference.log")
            jobs.start("rl", cmds["rl"], env, out / "rl.log")
            jobs.wait("rl")
    run = out / "exp10-gsm8k"
    for step in cfg["checkpoints"]["steps"]:
        if not (run / "weights" / f"step_{step}" / "model.safetensors").is_file():
            raise FileNotFoundError(f"Missing model export at step {step}")
    # Finished broadcasts are disposable. Hard-linked selected weights live separately.
    if (run / "broadcasts").is_dir():
        shutil.rmtree(run / "broadcasts")
    traces = run / "monitors/file/traces"
    if traces.is_dir():
        shutil.rmtree(traces)


def main():
    from importlib.metadata import version

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--sweep-only", action="store_true")
    args = parser.parse_args()
    if not args.run_id.startswith("exp10-") or Path(args.run_id).name != args.run_id or args.gpu < 0:
        parser.error("Expected an Exp10 run name and GPU ordinal")
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    validate(cfg)
    cuda = Path(sys.prefix) / "lib/python3.12/site-packages/nvidia/cu13"
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_NO_USAGE_STATS="1",
                      WANDB_MODE="disabled", CUDA_HOME=str(cuda),
                      PATH=f"{Path(sys.executable).parent}:{cuda}/bin:{os.environ['PATH']}")
    for repo in (ROOT, SPECTRAL):
        print(repo, subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip())
    print("argv", sys.argv, "versions", {k: version(k) for k in ("torch", "transformers", "vllm")}, flush=True)
    if version("vllm") != "0.30.0":
        raise ValueError("Expected PrimeRL's locked vLLM 0.30.0")
    if args.dry_run:
        with TemporaryDirectory(prefix="exp10-dry-") as tmp:
            train(cfg, Path(tmp), args.gpu, True)
        return
    out = ROOT / "outputs" / args.run_id
    if not args.sweep_only:
        train(cfg, out, args.gpu, False)
        print("Training complete. Starting CPU reconstruction and standalone evaluation.", flush=True)
        time.sleep(5)
    check_free(args.gpu)
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONPATH")}
    env.update(PYTHONPATH=f"{SPECTRAL}:{SPECTRAL / 'src'}", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    cmd = ["uv", "run", "--offline", "--no-sync", "python", "-Bu", "-m", "experiments.exp10",
           "--evaluate", str(CONFIG.with_name("evaluate.py")), "--run-id", args.run_id, "--gpu", str(args.gpu)]
    print("command", *cmd, flush=True)
    subprocess.run(cmd, cwd=SPECTRAL, env=env, check=True)
    print("Exp10 finished", out / "results.csv", flush=True)


if __name__ == "__main__":
    main()
