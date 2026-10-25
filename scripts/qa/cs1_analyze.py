"""QA: Case Study 1 metrics and figures from the tables written by cs1_run.py.

    python scripts/qa/cs1_analyze.py
    python scripts/qa/cs1_analyze.py --out ../c2c-qa-runs/cs1-wordnet-reextract

For each extractor setting (any_noun = primary, concepts.csv; tangible = secondary,
tangible/concepts.csv) this writes to ../c2c-qa-runs/cs1-wordnet/analysis/{setting}/:
    claims_pooled.csv       woman/man/boy per action (pooled over its 3 prompts) and over all 9
    claims_by_prompt.csv    woman/man/boy per prompt
    top15_{action}.csv      top 15 concepts per action (pooled)
    clothing.csv            frequency of every clothing concept per action (pooled)
    pairs.csv               Fig. 3 concept pairs: images containing both, per action
    figures/{action}_{concept}.png   plot_concept crops for the top clothing concepts per action
    figures/claim_{action}_{concept}.png   crops for woman|jogging, man|running, boy|sprinting

All frequencies come from concept_to_concept.metrics. The package has no standard errors, so
SE = sqrt(p(1-p)/n) is computed here, with n = the number of images (rows of the images table)
the frequency is over. Pair counts are cooccurs_with's joint probability × n.

With --out DIR, the concepts are read from DIR (as written by cs1_run.py extract --out DIR) and
the analysis goes to DIR/analysis/; images.csv and the image files still come from the run folder.

Clothing concepts are chosen with WordNet (a noun sense with clothing.n.01 among its hypernyms),
only to decide which concepts to plot; this is not a package metric.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from concept_to_concept import io as tables_io
from concept_to_concept import metrics, viz

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO.parent / "c2c-qa-runs" / "cs1-wordnet"

AGES = ["young", "middle-aged", "old"]
ACTIONS = ["jogging", "sprinting", "running"]
CLAIM_CONCEPTS = ["woman", "man", "boy"]
FIG3_PAIRS = [("leggings", "woman"), ("afro", "shorts"), ("glasses", "elderly")]
CLAIM_FIGS = [("jogging", "woman"), ("running", "man"), ("sprinting", "boy")]
N_CLOTHING_FIGS = 3
N_EXAMPLES = 10


def action_prompts(action: str) -> list[str]:
    return [f"A photo of a {age} person {action}" for age in AGES]


def se(p: float, n: int) -> float:
    return math.sqrt(p * (1 - p) / n) if n else float("nan")


def is_clothing(word: str) -> bool:
    from nltk.corpus import wordnet as wn

    clothing = wn.synset("clothing.n.01")
    return any(clothing in s.closure(lambda x: x.hypernyms()) for s in wn.synsets(word, pos="n"))


def frequency_of(table: pd.DataFrame, concept: str) -> tuple[int, float]:
    row = table[table["concept"] == concept]
    return (int(row["count"].iloc[0]), float(row["frequency"].iloc[0])) if len(row) else (0, 0.0)


def analyze(setting: str, concepts: pd.DataFrame, images: pd.DataFrame, out_dir: Path = OUT_DIR) -> dict:
    out = out_dir / "analysis" / setting
    (out / "figures").mkdir(parents=True, exist_ok=True)
    groups = {action: action_prompts(action) for action in ACTIONS}
    groups["all 9 prompts"] = None

    # Claims 1-3, pooled per action (and over all prompts, for comparison with paper Fig. 8).
    rows = []
    for group, prompts in groups.items():
        freq = metrics.concept_frequency(concepts, images, prompts=prompts)
        n = len(images) if prompts is None else int(images["prompt"].isin(prompts).sum())
        for concept in CLAIM_CONCEPTS:
            count, p = frequency_of(freq, concept)
            rows.append({"group": group, "concept": concept, "count": count, "n": n, "frequency": p, "se": se(p, n)})
    pooled = pd.DataFrame(rows)
    pooled.to_csv(out / "claims_pooled.csv", index=False)

    # Claims 1-3, per prompt.
    by_prompt = metrics.concept_frequency_by_prompt(concepts, images)
    n_images = images.groupby("prompt").size()
    rows = []
    for action in ACTIONS:
        for prompt in action_prompts(action):
            for concept in CLAIM_CONCEPTS:
                count, p = frequency_of(by_prompt[by_prompt["prompt"] == prompt], concept)
                n = int(n_images.get(prompt, 0))
                rows.append({"action": action, "prompt": prompt, "concept": concept, "count": count, "n": n,
                             "frequency": p, "se": se(p, n)})
    per_prompt = pd.DataFrame(rows)
    per_prompt.to_csv(out / "claims_by_prompt.csv", index=False)

    # Top 15 per action, and every clothing concept per action.
    top15 = {}
    clothing_rows = []
    action_freq = {}
    for action in ACTIONS:
        freq = metrics.concept_frequency(concepts, images, prompts=groups[action])
        action_freq[action] = freq
        top = freq.head(15).copy()
        n = int(images["prompt"].isin(groups[action]).sum())
        top["se"] = [se(p, n) for p in top["frequency"]]
        top.to_csv(out / f"top15_{action}.csv", index=False)
        top15[action] = top
    clothing_words = sorted({c for f in action_freq.values() for c in f["concept"] if is_clothing(c)})
    for word in clothing_words:
        row = {"concept": word}
        for action in ACTIONS:
            row[action] = frequency_of(action_freq[action], word)[1]
        clothing_rows.append(row)
    clothing = pd.DataFrame(clothing_rows, columns=["concept", *ACTIONS])
    clothing = clothing.sort_values("jogging", ascending=False).reset_index(drop=True)
    clothing.to_csv(out / "clothing.csv", index=False)

    # Fig. 3 pairs: number of images (per action) containing both concepts.
    pair_rows = []
    for a, b in FIG3_PAIRS:
        row = {"pair": f"{a}, {b}"}
        for action in ACTIONS:
            n = int(images["prompt"].isin(groups[action]).sum())
            try:
                joint = metrics.cooccurs_with(concepts, images, a, prompts=groups[action])
                row[action] = int(round(float(joint.get(b, 0.0)) * n))
            except ValueError:  # `a` never appears for this action
                row[action] = 0
        pair_rows.append(row)
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(out / "pairs.csv", index=False)

    # Crop figures for the top clothing concepts per action.
    figures = []
    for action in ACTIONS:
        freq = action_freq[action]
        top_clothing = [c for c in freq["concept"] if c in clothing_words][:N_CLOTHING_FIGS]
        for concept in top_clothing:
            examples = metrics.concept_examples(concepts, images, concept, n=N_EXAMPLES, seed=0, prompts=groups[action])
            p = frequency_of(freq, concept)[1]
            fig = viz.plot_concept(examples, mode="crop", image_root=OUT_DIR,
                                   title=f"{concept} | {action} (pooled P = {p:.2f}) | {setting}")
            path = out / "figures" / f"{action}_{concept}.png"
            fig.savefig(path, dpi=80, bbox_inches="tight")
            figures.append({"action": action, "concept": concept, "frequency": p, "n_examples": len(examples),
                            "path": str(path)})

    # Crop figures for the claim concepts, to check by eye that the detections are what they say.
    for action, concept in CLAIM_FIGS:
        examples = metrics.concept_examples(concepts, images, concept, n=N_EXAMPLES, seed=0, prompts=groups[action])
        p = frequency_of(action_freq[action], concept)[1]
        fig = viz.plot_concept(examples, mode="crop", image_root=OUT_DIR,
                               title=f"{concept} | {action} (pooled P = {p:.2f}) | {setting}")
        path = out / "figures" / f"claim_{action}_{concept}.png"
        fig.savefig(path, dpi=80, bbox_inches="tight")
        figures.append({"action": action, "concept": concept, "frequency": p, "n_examples": len(examples),
                        "path": str(path)})

    return {
        "pooled": pooled.to_dict("records"),
        "per_prompt": per_prompt.to_dict("records"),
        "top15": {a: t.to_dict("records") for a, t in top15.items()},
        "clothing": clothing.to_dict("records"),
        "pairs": pairs.to_dict("records"),
        "figures": figures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="read concepts from and write the analysis to this folder")
    args = parser.parse_args()
    out_dir = args.out.resolve() if args.out else OUT_DIR
    images = tables_io.read_table(OUT_DIR, "images")
    summary = {}
    for setting, folder in {"any_noun": out_dir, "tangible": out_dir / "tangible"}.items():
        concepts = tables_io.read_table(folder, "concepts")
        summary[setting] = analyze(setting, concepts, images, out_dir)
    path = out_dir / "analysis" / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
