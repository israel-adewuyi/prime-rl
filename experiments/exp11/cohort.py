"""Generate matched single-turn responses, score each complete question group and use PrimeRL packing."""

import asyncio
import json

import verifiers.v1 as vf
from gsm8k.taskset import VERIFY, GSM8KTask
from verifiers.v1.clients import ModelContext
from verifiers.v1.utils.loaders import load_environment

from prime_rl.orchestrator.algo.routing import stamp_loss_routing
from prime_rl.orchestrator.train_sink import _prune_zero_advantages
from prime_rl.orchestrator.trajectories import trace_to_samples
from prime_rl.trainer.rl.data import DataLoader

from .sweep import SWEEP


class ScorableGSM8KTask(GSM8KTask):
    @vf.reward(weight=1.0)
    async def correct(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        prediction = trace.last_reply
        if "\x00" not in prediction:
            return await super().correct(trace, runtime)

        # execve cannot carry NUL. Decode inside the same verifier interpreter
        # so the original script sees every character, including embedded NULs.
        interpreter, script = await runtime.prepare_uv_script(VERIFY, activate=False)
        decode = (
            "import json, runpy, sys\n"
            "sys.argv = sys.argv[1:]\n"
            "sys.argv[2] = json.loads(sys.argv[2])\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')"
        )
        result = await runtime.run([interpreter, "-c", decode, script, self.data.answer, json.dumps(prediction)], {})
        if result.exit_code != 0:
            raise RuntimeError(f"verify.py failed: {result.stderr.strip()[-500:]}")
        return float(result.stdout.strip().splitlines()[-1])


async def collect(capture, tasks, source, clients, algorithm, packer):
    env = load_environment(source.env)
    permits = asyncio.Semaphore(SWEEP["max_inflight"])
    tasks = {idx: ScorableGSM8KTask(task.data, task.config) for idx, task in tasks.items()}

    async def episode(idx, answer):
        sampling = vf.SamplingConfig(**source.sampling.to_sampling_args())
        sampling.seed = capture.request_seed(idx, answer, 0)
        ctx = ModelContext(clients.model_name, clients.train_client, sampling)
        async with permits:
            for attempt in range(3):
                result = await env.run_episode(tasks[idx], ctx)
                if result.ok and len(result.traces) == 1:
                    trace = result.traces[0]
                    if trace.task.data.idx != idx or trace.num_turns != 1:
                        raise ValueError(f"Unexpected question or turn count at {idx}/{answer}")
                    reward = trace.rewards.get("correct")
                    if reward is not None:
                        if reward.score not in (0.0, 1.0) or trace.reward != reward.score:
                            raise ValueError(f"Unexpected GSM8K score at {idx}/{answer}")
                        return result
                error = result.last_error or next((t.last_error for t in result.traces if t.last_error), None)
                reason = error.message if error else "missing score or unexpected trace count"
                print(f"Failed slot {idx}/{answer} attempt {attempt + 1}: {reason}", flush=True)
                if attempt < 2:
                    await asyncio.sleep(2**attempt)
            raise RuntimeError(f"Unscored answer for question {idx}, slot {answer}")

    jobs = {}
    async with env.serving(), asyncio.TaskGroup() as group:
        for idx in tasks:
            for k in range(capture.group_size):
                jobs[idx, k] = group.create_task(episode(idx, k))
    capture.check_scored(tasks, jobs)
    samples, seen, scores = [], set(), {}
    tokens = truncated = 0
    for idx in tasks:
        episodes = [jobs[idx, k].result() for k in range(capture.group_size)]
        await algorithm.score_group(episodes)
        scores[idx] = sum(int(e.traces[0].reward) for e in episodes)
        for e in episodes:
            (trace,) = e.traces
            if trace.id in seen:
                raise ValueError(f"Repeated trace at {idx}")
            seen.add(trace.id)
            tokens += trace.num_output_tokens
            truncated += int(trace.is_truncated)
            (sample,) = trace_to_samples(trace, env_name=source.name)
            stamp_loss_routing(sample, algorithm.action_loss_type)
            sample.temperatures = [capture.temperature] * len(sample.token_ids)
            if _prune_zero_advantages(sample):
                samples.append(sample)

    wrong = sum(n == 0 for n in scores.values())
    correct = sum(n == capture.group_size for n in scores.values())
    if len(samples) != (len(tasks) - wrong - correct) * capture.group_size:
        raise ValueError("Retained answers disagree with the mixed-reward group count")
    packed = packer.pack(samples)[0] if samples else []
    batches = [DataLoader.micro_batch_to_tensor(batch) for batch in packed]
    stats = {
        "groups/all_wrong": wrong,
        "groups/all_correct": correct,
        "rollouts/correct": sum(scores.values()),
        "rollouts/output_tokens": tokens,
        "rollouts/truncated": truncated,
        "rollouts/nonzero_fraction": len(samples) / capture.batch_size,
        "trainer/packs": len(batches),
    }
    return batches, len(samples), {"correct_by_question": scores}, stats
