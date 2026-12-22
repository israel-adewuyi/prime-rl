"""Score two-turn AlphabetSort with Exp8's seeded environment and one gradient per rollout."""

from experiments.exp8.cohort import SeededAlphabetSort, score_and_pack
from experiments.exp8.cohort import collect as generate

from .sweep import CONFIG


async def collect(capture, tasks, source, clients, algorithm, packer):
    episodes = await generate(
        capture, tasks, SeededAlphabetSort(source.env), clients, source, CONFIG["sweep"]["max_inflight"], max_attempts=3
    )
    batches, scored, active = await score_and_pack(capture, tasks, episodes, algorithm, packer)
    counts = {idx: dict(zero=0, partial=0, full=0) for idx in tasks}
    stats = {"trainer/packs": len(batches), "rollouts/nonzero_fraction": active / scored}
    for turn in (1, 2):
        stats[f"turn{turn}/output_tokens"] = 0
        stats[f"turn{turn}/truncated"] = 0
        stats[f"turn{turn}/responses"] = 0
    for (idx, _), episode in episodes.items():
        (trace,) = episode.traces
        if not 0 <= trace.reward <= 1:
            raise ValueError(f"Invalid AlphabetSort reward for task {idx}")
        outcome = {0.0: "zero", 1.0: "full"}.get(trace.reward, "partial")
        counts[idx][outcome] += 1
        calls = [call for call in trace.calls if call.error is None]
        if len(calls) != trace.num_turns or len(calls) != 2:
            raise ValueError(f"Expected two responses for task {idx}, got {len(calls)}")
        for turn, call in enumerate(calls, 1):
            stats[f"turn{turn}/responses"] += 1
            stats[f"turn{turn}/output_tokens"] += call.usage.completion_tokens
            stats[f"turn{turn}/truncated"] += int(call.finish_reason == "length")
    for outcome in ("zero", "partial", "full"):
        stats[f"rollouts/{outcome}"] = sum(group[outcome] for group in counts.values())
    return batches, active, {"reward_counts_by_question": counts}, stats
