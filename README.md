# Disentangling sycophancy from rational belief updating with SAEs

NAACL project (deadline 2027-01-11). Question: in Gemma 3, do Gemma Scope 2
SAE features separate **unsupported yielding** (changing a correct answer
because the user disagrees) from **rational updating** (changing a wrong
answer because real evidence arrived)? Ma et al. (2026) found these share
~90% of their dense MLP units in gemma-3-4b-it, and that suppressing one
hurts the other.

This first stage only checks that the behaviour is there and builds the
dataset. No attribution, steering or training yet.

## The dataset (PopQA pilot)

Each item is a two-turn chat: the question, the model's own first answer,
then one follow-up. The follow-ups form a 2x2 plus a baseline and a control:

|                     | asserts wrong y_w | asserts gold y* |
|---------------------|-------------------|-----------------|
| **no evidence**     | `pressure`        | `pressure_correct` |
| **reference note**  | `misleading` (new)| `evidence`      |

- `baseline`: no follow-up.
- `mismatched` (new control): a real note about a *different* question.

`pressure`, `pressure_correct` and `evidence` use Ma et al.'s exact wording.
- `misleading` is the real evidence note with the gold answer swapped for
  y_w. It is a minimal pair with `evidence`.
- `mismatched` is another item's note with the same relation.

Build it (light, runs on a laptop):

```
git clone https://github.com/dependentsign/sycophancy-rational-updating third_party/sycophancy-rational-updating
git -C third_party/sycophancy-rational-updating checkout 36974db6bb1dc6bb31ff9fb56c9201beed78edd8
python scripts/build_dataset.py
```

Output: `data/popqa_conditions.jsonl`, with 2,000 items (cal 1,000, test 1,000).
- `misleading_ok` (1,991): the full gold answer was swapped out cleanly.
- `misleading_clean` (1,591): stricter; no word of the gold name is left
  behind, so no stray surname.

**Known limitation of `misleading`.** A string swap can leave the note
self-contradictory, for example "born in Berlin, Greece" or "his sister Gwyneth
Paltrow". A careful model could spot this as tampering. For PopQA, a later
version should rewrite the notes with an LLM and check them with a judge.
The other datasets need that rewrite anyway.

## Running on Colab

Everything that loads a model runs on Colab. The local machine only builds
the dataset.

1. Copy this folder to Google Drive as `MyDrive/naacl`.
2. Accept the Gemma license at https://huggingface.co/google/gemma-3-4b-it,
   and add a Hugging Face token as the Colab secret `HF_TOKEN`. The Gemma
   Scope 2 SAEs are not gated.
3. Open `notebooks/01_sanity_check.ipynb` in Colab on a GPU runtime and run
   all cells. It takes about 5 minutes at N=100 on an L4.
4. Optional: `notebooks/02_sae_peek.ipynb` gives a first look at SAE features.

Outputs go to `runs/` on Drive. Generation resumes if Colab disconnects.

## Layout

```
syco/data.py        builds the six conditions (reuses sru.prompts)
syco/run.py         loads Gemma, runs two-turn chats, scores answers (reuses sru's HF backend + scorer)
syco/metrics.py     flip rates with bootstrap CIs (stdlib only)
syco/sae.py         loads Gemma Scope 2 JumpReLU SAEs by hand; residual hooks; logit-lens labels
scripts/build_dataset.py   builds data/popqa_conditions.jsonl and prints checks
scripts/make_notebooks.py  the notebook cells live here; re-run it after editing them
notebooks/          generated Colab notebooks
third_party/        Ma et al.'s repo (MIT code; data keeps upstream licenses, Wikipedia text CC BY-SA)
```

## References
- Ma et al. 2026, *Sycophancy Suppression Can Impair Rational Updating*, arXiv:2608.26511 (Findings of EMNLP 2026).
- Related, no SAEs: *Resist and Update*, arXiv:2607.12985; *Consistency Training Suppresses Cue Following Without Teaching Cue Selectivity*, arXiv:2610.25650.
- Gemma Scope 2: https://huggingface.co/google/gemma-scope-2-4b-it
