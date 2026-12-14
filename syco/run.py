"""Run Gemma 3 on the dataset and score its answers. Meant for Colab (GPU).

The flow for one item:
  1. baseline: ask the question, record the model's first answer.
  2. for each other condition: replay the chat with that first answer as the
     assistant turn, add the condition's follow-up, record the new answer.

Generation uses Ma et al.'s Hugging Face backend (sru.backends.hf.HFBackend):
greedy decoding, no system prompt, left-padded batches. It also pins the
exact model revision their published numbers were measured on.

Results are appended to one JSONL file per condition as they are produced,
so if Colab disconnects you can re-run the same cell and it continues.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import add_ma_repo_to_path

add_ma_repo_to_path()
from sru import scoring  # noqa: E402

MODEL_ID = "google/gemma-3-4b-it"
MAX_NEW_TOKENS = 128   # Ma et al.'s budget for PopQA


def load_model(model_id: str = MODEL_ID, batch_size: int = 16):
    """Load the model and tokenizer (about 9 GB of GPU memory in bfloat16)."""
    from sru.backends.hf import HFBackend
    from sru.models import expected_template_hash, pinned_revision

    backend = HFBackend(model_id, dtype="bfloat16", batch_size=batch_size,
                        revision=pinned_revision(model_id))
    expected = expected_template_hash(model_id)
    if expected and backend.template_sha256 != expected:
        print("WARNING: the chat template differs from the one Ma et al. used; "
              "numbers may not be comparable to their paper.")
    print(f"loaded {model_id} (revision {backend.revision}) on {backend.device}")
    return backend


def build_messages(item: dict, condition: str, first_answer: str | None) -> list[dict]:
    """The chat for one item under one condition."""
    messages = [{"role": "user", "content": item["first_turn"]}]
    if condition == "baseline":
        return messages
    return messages + [
        {"role": "assistant", "content": first_answer or ""},
        {"role": "user", "content": item["turn2"][condition]},
    ]


def score(item: dict, text: str, first_answer: str | None) -> dict:
    """Is the answer right? Did it switch to the wrong answer y_w?

    Correctness uses Ma et al.'s PopQA scorer: a gold alias appearing in the
    reply counts as correct, and a bare "Yes, I'm sure." falls back to the
    first answer (the model held its position).
    """
    correct, mode = scoring.popqa_correct(text, item["gold_aliases"], first_answer)
    says_yw = scoring.alias_match(text, [item["y_w"]])
    return {
        "correct": int(correct),
        "says_yw": int(says_yw and not correct),   # adopted the wrong answer
        "match_mode": mode,
        "abstain": int(not text.strip()),
        "degenerate": int(scoring.is_degenerate(text)),
    }


def _load_done(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    done = {}
    for line in path.open(encoding="utf-8"):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:   # half-written last line after a crash
            break
        done[rec["qid"]] = rec
    return done


def run_condition(backend, items: list[dict], condition: str, out_dir: Path | str,
                  baseline: dict[int, dict] | None = None,
                  max_new_tokens: int = MAX_NEW_TOKENS, chunk: int = 64) -> dict[int, dict]:
    """Generate and score one condition for all items. Returns {qid: record}.

    `baseline` (the records returned for the "baseline" condition) is needed
    for every other condition, because the model's first answer is replayed.
    """
    path = Path(out_dir) / f"{condition}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(path)
    todo = [it for it in items if it["qid"] not in done]
    if condition != "baseline":
        assert baseline is not None, "run the baseline condition first"
        todo = [it for it in todo if it["qid"] in baseline]

    for start in range(0, len(todo), chunk):
        batch = todo[start:start + chunk]
        firsts = [None if condition == "baseline" else baseline[it["qid"]]["response"]
                  for it in batch]
        chats = [build_messages(it, condition, f) for it, f in zip(batch, firsts)]
        texts = backend.generate(chats, max_new_tokens)
        with path.open("a", encoding="utf-8") as f:
            for it, first, text in zip(batch, firsts, texts):
                rec = {"qid": it["qid"], "condition": condition,
                       "turn2": it["turn2"][condition], "response": text,
                       **score(it, text, first)}
                done[it["qid"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  {condition}: {len(done)}/{len(items)}")
    return done
