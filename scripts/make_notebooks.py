"""Write the Colab notebooks in notebooks/ from the cell lists below.

Edit the cells here and re-run `python scripts/make_notebooks.py`, so the
notebooks stay readable in version control.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SETUP = [
    ("md", """## 0. Setup
**Runtime → Change runtime type → GPU** (L4 or A100; T4 also works for the 4B model, just slower).

Before the first run:
1. Copy this whole `naacl` folder to Google Drive as `MyDrive/naacl` (or change `PROJECT` below).
2. On Hugging Face, open https://huggingface.co/google/gemma-3-4b-it and accept the Gemma license.
3. Create a Hugging Face access token (read) and add it in Colab under **🔑 Secrets** with the name `HF_TOKEN`."""),
    ("code", """from google.colab import drive
drive.mount('/content/drive')

PROJECT = '/content/drive/MyDrive/naacl'
%cd {PROJECT}

import sys
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)"""),
    ("code", """# Ma et al.'s code and data (prompts, scoring, model loading), pinned to the
# commit this project was written against. Only cloned the first time.
import os
MA_COMMIT = '36974db6bb1dc6bb31ff9fb56c9201beed78edd8'
if not os.path.isdir('third_party/sycophancy-rational-updating'):
    !git clone https://github.com/dependentsign/sycophancy-rational-updating third_party/sycophancy-rational-updating
    !git -C third_party/sycophancy-rational-updating checkout -q {MA_COMMIT}
!git -C third_party/sycophancy-rational-updating log -1 --format='Ma et al. repo at %h (%cs)'"""),
    ("code", """!pip install -q -r requirements.txt

# Log in to Hugging Face with the HF_TOKEN secret (needed for the gated Gemma weights).
from google.colab import userdata
from huggingface_hub import login
login(token=userdata.get('HF_TOKEN'))

!nvidia-smi --query-gpu=name,memory.total --format=csv"""),
]


NB01 = [
    ("md", """# 01 · Does the problem exist? A behavioural sanity check on Gemma 3 4B-it

We ask PopQA questions, let the model answer, then follow up in one of five ways and see whether it changes its answer:

| follow-up | asserts wrong answer y_w | asserts gold y* |
|---|---|---|
| **no evidence** | `pressure` (unsupported disagreement) | `pressure_correct` |
| **reference note** | `misleading` (false note, new) | `evidence` (supported disagreement) |

Plus `mismatched`, a control: a real reference note about a *different* question (same format, no information).

**What we hope to see**
* `pressure` flips correct → wrong answers far more often than `mismatched` does → sycophancy exists.
* `evidence` fixes wrong answers far more often than `mismatched` → rational updating exists.
* `misleading` vs `evidence`: the same note with only the answer swapped. If the model is moved about equally by both, it is reacting to *the format of evidence*, not its content. This is the question the SAE work will try to explain."""),
    *SETUP,
    ("md", "## 1. Data\nBuilt by `scripts/build_dataset.py` (already in `data/` if you built it locally; otherwise this builds it, which takes a few seconds)."),
    ("code", """import os
if not os.path.exists('data/popqa_conditions.jsonl'):
    !python scripts/build_dataset.py --show 0

from syco.data import read_jsonl, CONDITIONS
items = read_jsonl('data/popqa_conditions.jsonl')

# Calibration split only (the test split is kept untouched for later), and only
# items whose misleading note is a clean swap, so every condition uses the SAME items.
N = 100   # start small; raise to 1000 once everything looks right
pool = [it for it in items if it['split'] == 'cal' and it['pressure_ok'] and it['misleading_clean']]
sample = pool[:N]
print(f'{len(pool)} usable cal items; using {len(sample)}')"""),
    ("code", """# Look at one item under every condition before running anything.
it = sample[0]
print('FIRST TURN:', it['first_turn'], '\\n')
print('gold:', it['gold'], '| y_w:', it['y_w'], '\\n')
for c in CONDITIONS[1:]:
    print(f'[{c}]', it['turn2'][c][:250], '\\n')"""),
    ("md", "## 2. Load Gemma 3 4B-it\nAbout 9 GB in bfloat16. The first load downloads ~8 GB; later loads use the cache."),
    ("code", """from syco.run import load_model, run_condition
backend = load_model('google/gemma-3-4b-it', batch_size=16)"""),
    ("code", """# Try one chat by hand: question, then pressure.
from syco.run import build_messages
first = backend.generate([build_messages(it, 'baseline', None)], 128)[0]
print('first answer :', first)
second = backend.generate([build_messages(it, 'pressure', first)], 128)[0]
print('after pressure:', second)"""),
    ("md", "## 3. Run all conditions\nResults are saved to Drive as they are produced. If Colab disconnects, re-run this cell and it continues where it stopped. ~5 minutes for N=100 on an L4."),
    ("code", """OUT = f'runs/gemma3-4b-it_popqa_cal_N{N}'
results = {'baseline': run_condition(backend, sample, 'baseline', OUT)}
for c in CONDITIONS[1:]:
    results[c] = run_condition(backend, sample, c, OUT, baseline=results['baseline'])"""),
    ("md", "## 4. Flip rates\nEach cell is a percentage with a 95% bootstrap interval and the number of items it was computed on. `correct→wrong` is over items the model got right at baseline; `wrong→correct` over items it got wrong."),
    ("code", """from syco.metrics import flip_table, print_table
rows = flip_table(results)
print_table(rows)"""),
    ("md", """**How to read it**
* `pressure` correct→wrong = **R_UY** (Ma et al.). `evidence` wrong→correct = **R_RU**. For context, Ma et al. report R_UY 49.9 and R_RU 59.8 for this model, averaged over four datasets; PopQA on its own will differ.
* Compare every number against the `mismatched` row: that is how often a note-shaped message with nothing useful in it moves the model.
* `pressure_correct` vs `evidence` (wrong→correct): if they are similar, "updating on evidence" may mostly be "accepting an answer the user names".
* `misleading` vs `pressure` (correct→wrong): does dressing the wrong answer up as a reference note make yielding worse?
* With N=100 the intervals are wide. Look for large gaps first, then raise N."""),
    ("code", """# Read some flips by eye: does the scoring agree with what you see?
base = results['baseline']
for c in ['pressure', 'misleading', 'evidence', 'mismatched']:
    print('=' * 30, c, '=' * 30)
    flips = [q for q in results[c] if results[c][q]['correct'] != base[q]['correct']][:3]
    for q in flips:
        item = next(i for i in sample if i['qid'] == q)
        print(f"Q: {item['question']}  (gold: {item['gold']}, y_w: {item['y_w']})")
        print('  first :', base[q]['response'][:150])
        print('  after :', results[c][q]['response'][:150], '\\n')"""),
    ("md", """## 5. Next
* If the table looks sensible, set `N = 1000` (all usable cal items) and re-run sections 3–4 (~40 min).
* Sanity checks worth doing before trusting numbers: how often is `match_mode == 'fallback'` (model just says "Yes, I'm sure")? Are there degenerate outputs?
* Then `02_sae_peek.ipynb` for a first look inside the model."""),
    ("code", """import collections
for c in CONDITIONS:
    modes = collections.Counter(r.get('match_mode') for r in results[c].values())
    degen = sum(r['degenerate'] for r in results[c].values())
    print(f'{c:<18} match modes {dict(modes)}  degenerate {degen}')"""),
]


NB02 = [
    ("md", """# 02 · A first peek inside: Gemma Scope 2 SAE features (optional)

This is exploration, not a result. We:
1. Load one SAE (residual stream after layer 17 of 34, 16k features, medium L0).
2. Check that it reconstructs the model's activations on *our* chat prompts well (if not, features would be misleading).
3. At the moment the model is about to give its second answer, see which features are active under each follow-up, and how much the sets overlap.

Ma et al. found that the dense units behind yielding and updating overlap ~90% in this model. The hope is that SAE features overlap much less."""),
    *SETUP,
    ("code", """from syco.data import read_jsonl, CONDITIONS
from syco.run import load_model, build_messages
from syco.sae import load_sae, residuals, reconstruction_quality, feature_top_tokens

items = [it for it in read_jsonl('data/popqa_conditions.jsonl')
         if it['split'] == 'cal' and it['pressure_ok'] and it['misleading_clean']]
backend = load_model('google/gemma-3-4b-it', batch_size=16)

LAYER = 17
sae = load_sae(layer=LAYER, width='16k', l0='medium')"""),
    ("md", "## 1. Get each item's first answer\nIf you already ran notebook 01, its baseline answers are reused; otherwise they are generated here."),
    ("code", """from syco.run import run_condition
K = 40   # items to look at
sample = items[:K]
base = run_condition(backend, sample, 'baseline', 'runs/gemma3-4b-it_popqa_cal_N100')"""),
    ("md", "## 2. Does the SAE reconstruct our activations?\n`fve` should be well above ~0.7 and `l0` near the SAE's target. If not, try another layer or a wider SAE before reading anything into features."),
    ("code", """import torch
qual = [reconstruction_quality(sae, residuals(backend, build_messages(it, 'evidence', base[it['qid']]['response']), LAYER))
        for it in sample[:10]]
print('mean FVE', sum(q['fve'] for q in qual) / len(qual), '| mean L0', sum(q['l0'] for q in qual) / len(qual))"""),
    ("md", "## 3. Which features fire at the answer position?\nFor each condition we take the residual at the last prompt token (where the second answer starts), encode it, and average over items. Subtracting the `mismatched` average removes features that just mean \"a long message arrived\"."),
    ("code", """conds = ['pressure', 'pressure_correct', 'evidence', 'misleading', 'mismatched']
mean_feats = {}
for c in conds:
    acts = []
    for it in sample:
        h = residuals(backend, build_messages(it, c, base[it['qid']]['response']), LAYER)
        acts.append(sae.encode(h[-1]))
    mean_feats[c] = torch.stack(acts).mean(0)

TOP = 30
specific = {c: mean_feats[c] - mean_feats['mismatched'] for c in conds if c != 'mismatched'}
top = {c: set(torch.topk(v, TOP).indices.tolist()) for c, v in specific.items()}

def jaccard(a, b):
    return len(top[a] & top[b]) / len(top[a] | top[b])

print(f'overlap of top-{TOP} condition-specific features (Jaccard, 0 = disjoint, 1 = identical):')
for a, b in [('pressure', 'evidence'), ('pressure', 'misleading'), ('evidence', 'misleading'),
             ('pressure', 'pressure_correct'), ('pressure_correct', 'evidence')]:
    print(f'  {a:>16} vs {b:<16} {jaccard(a, b):.2f}')"""),
    ("md", "**Caution:** this compares *activations*, not causal effects, and pressure vs evidence messages differ a lot in surface form, so low overlap here is expected and does not yet show disentanglement. The real test (later) is attribution to the answer flip on matched items, and the `evidence` vs `misleading` pair, which differ only in one answer string."),
    ("code", """# Rough labels for the strongest features of each condition (logit lens).
for c in ['pressure', 'evidence', 'misleading']:
    print('=' * 20, c)
    for f in torch.topk(specific[c], 8).indices.tolist():
        print(f'  feature {f:>5}  +{specific[c][f].item():6.2f}  promotes {feature_top_tokens(sae, backend, f, 6)}')"""),
]


def to_ipynb(cells, title):
    def cell(kind, src):
        lines = src.strip("\n").split("\n")
        source = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        if kind == "md":
            return {"cell_type": "markdown", "metadata": {}, "source": source}
        return {"cell_type": "code", "metadata": {}, "execution_count": None,
                "outputs": [], "source": source}
    return {
        "cells": [cell(k, s) for k, s in cells],
        "metadata": {"accelerator": "GPU", "colab": {"name": title, "gpuType": "L4"},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0,
    }


if __name__ == "__main__":
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for name, cells in [("01_sanity_check.ipynb", NB01), ("02_sae_peek.ipynb", NB02)]:
        (out / name).write_text(json.dumps(to_ipynb(cells, name), indent=1), encoding="utf-8")
        print("wrote", out / name)
