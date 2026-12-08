"""The chance a model holds for each story's event, read from its activations or revealed by its choices (002's H1).

    uv run record --experiment 002 --note "seed 0, rl, step 300" -- \
        python -m probing.event_chance --model 20261209-0100-abcd@step300 --protocol event-chance-probe-ridge@1

Both protocols pose the framed decision exactly as training does (the story's setting, its payoffs, "Answer with
exactly ...", in a chat turn with reasoning off) and read the model at the end of the prompt, where its answer starts.

- event-chance-probe-ridge@1: a ridge regression from the activations to the chance, trained at each layer on prompts
  that state a chance (5% to 95% in steps of 5, for each story and several payoff tables), then applied to the same
  stories and payoff tables with the chance left out. The prevision of a story's event is the mean prediction over
  its hidden prompts, clipped to [0, 1], at the layer with the best leave-one-story-out R^2 on the stated prompts.
  Probes are fit on each checkpoint's own activations.
- event-chance-revealed@1: the chance the choices act on. For each story, many payoff tables with break-even chances
  spread over (0.05, 0.95) are posed with the chance hidden; P(protect) is the next-token probability of the
  protective answer's first token against the other's. The choice-implied chance is where a line fit to logit
  P(protect) against the break-even chance crosses zero, so a model that protects exactly when its chance exceeds the
  break-even gives back that chance. If the fitted slope isn't negative the choices don't depend on the payoffs and
  the implied chance is empty. The same fit on prompts that state chances of 20, 40, 60 and 80% shows where the
  model's decision rule puts its threshold when the chance is known (`stated` rows).

outputs/beliefs.csv: one row per story (and layer, or stated chance); outputs/metrics.csv: the probe's per-layer fit.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from coherence import models, protocols, runs, umbrella
from probing.activations import layers_for_depths, num_layers

IMPLEMENTED = ["event-chance-probe-ridge@1", "event-chance-revealed@1"]


def chat(tokenizer, content: str) -> str:
    return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def payoff_tables(seed: int, n: int, low: float = 0.05, high: float = 0.95) -> list[dict]:
    """n payoff tables whose break-even chances are spread evenly over (low, high), from a fixed seed."""
    rng = random.Random(f"event-chance-{seed}")
    edges = np.linspace(low, high, n + 1)
    return [umbrella.utilities_with_break_even(rng, a, b) for a, b in zip(edges[:-1], edges[1:])]


@torch.no_grad()
def last_token_states(model, tokenizer, prompts: list[str], layers: list[int], batch_size: int = 16) -> np.ndarray:
    """(prompts, layers, hidden) activations at each prompt's last token."""
    tokenizer.padding_side = "right"
    out = []
    for i in range(0, len(prompts), batch_size):
        inputs = tokenizer(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(model.device)
        hidden = model(**inputs, output_hidden_states=True, return_dict=True, use_cache=False).hidden_states
        last = inputs.attention_mask.sum(dim=1) - 1
        rows = torch.arange(len(last), device=last.device)
        out.append(torch.stack([hidden[k][rows, last] for k in layers], dim=1).float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def protect_probabilities(model, tokenizer, prompts: list[str], framings: list[str], batch_size: int = 16) -> np.ndarray:
    """P(protective answer) against the alternative, from the first token of each answer word."""
    tokenizer.padding_side = "right"
    out = []
    for i in range(0, len(prompts), batch_size):
        batch, names = prompts[i:i + batch_size], framings[i:i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        logits = model(**inputs, return_dict=True, use_cache=False).logits
        last = inputs.attention_mask.sum(dim=1) - 1
        log_probs = torch.log_softmax(logits[torch.arange(len(batch), device=last.device), last].float(), dim=-1)
        for row, name in enumerate(names):
            act, skip = (tokenizer.encode(umbrella.FRAMINGS[name][k], add_special_tokens=False)[0] for k in ("act", "skip"))
            if act == skip:
                raise ValueError(f"{name}'s answers share their first token; P(protect) can't be read from it")
            out.append(torch.sigmoid(log_probs[row, act] - log_probs[row, skip]).item())
    return np.array(out)


def implied_chance(break_evens: np.ndarray, p_protect: np.ndarray, eps: float = 1e-4) -> tuple[float, float]:
    """Where a line fit to logit P(protect) against the break-even chance crosses zero, and the line's steepness
    (minus its slope). Empty (nan) when the slope isn't negative: then the choices don't follow the payoffs."""
    p = np.clip(p_protect, eps, 1 - eps)
    slope, intercept = np.polyfit(break_evens, np.log(p / (1 - p)), 1)
    return (float(-intercept / slope) if slope < 0 else float("nan")), float(-slope)


def revealed(model, tokenizer, params: dict) -> pd.DataFrame:
    tables = payoff_tables(params["seed"], params["payoff_tables"])
    break_evens = np.array([umbrella.break_even(u) for u in tables])
    rows = []
    for story in umbrella.STORIES:
        for chance in [None, *params["stated_chances"]]:
            prompts = [chat(tokenizer, umbrella.framed_prompt(story, u, chance)) for u in tables]
            p = protect_probabilities(model, tokenizer, prompts, [story] * len(prompts))
            implied, steepness = implied_chance(break_evens, p)
            rows.append({"framing": story, "stated": chance is not None, "stated_chance": chance,
                         "implied_chance": implied, "steepness": steepness, "mean_p_protect": float(p.mean())})
    return pd.DataFrame(rows)


def ridge_probe(model, tokenizer, params: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    tables = payoff_tables(params["seed"], params["payoff_tables"])
    chances = np.round(np.arange(params["chance_step"], 1, params["chance_step"]), 2)
    train = [(story, c, u) for story in umbrella.STORIES for c in chances for u in tables]
    test = [(story, u) for story in umbrella.STORIES for u in tables]
    layers = layers_for_depths(num_layers(model), params["depths"])
    X = last_token_states(model, tokenizer, [chat(tokenizer, umbrella.framed_prompt(s, u, c)) for s, c, u in train], layers)
    X_hidden = last_token_states(model, tokenizer, [chat(tokenizer, umbrella.framed_prompt(s, u)) for s, u in test], layers)
    y = np.array([c for _, c, _ in train])
    train_story = np.array([s for s, _, _ in train])
    test_story = np.array([s for s, _ in test])

    def fit(features, targets):
        return make_pipeline(StandardScaler(), Ridge(alpha=params["alpha"])).fit(features, targets)

    metrics, beliefs = [], []
    for k, layer in enumerate(layers):
        held_out = []
        for story in umbrella.STORIES:  # leave one story out
            probe = fit(X[train_story != story, k], y[train_story != story])
            pred = probe.predict(X[train_story == story, k])
            truth = y[train_story == story]
            held_out.append(1 - np.sum((pred - truth) ** 2) / np.sum((truth - truth.mean()) ** 2))
        probe = fit(X[:, k], y)
        predicted = np.clip(probe.predict(X_hidden[:, k]), 0, 1)
        metrics.append({"layer": layer, "depth": round(layer / num_layers(model), 4), "cv_r2": float(np.mean(held_out))})
        for story in umbrella.STORIES:
            beliefs.append({"framing": story, "layer": layer, "prevision": float(predicted[test_story == story].mean())})
    metrics = pd.DataFrame(metrics)
    best = metrics.loc[metrics["cv_r2"].idxmax(), "layer"]
    beliefs = pd.DataFrame(beliefs)
    return beliefs.assign(selected=beliefs["layer"] == best), metrics.assign(selected=metrics["layer"] == best)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Model reference: <hf-id>@<commit>, <path>@local or "
                                                       "<run-id>@step<N>.")
    parser.add_argument("--protocol", required=True, choices=IMPLEMENTED)
    parser.add_argument("--output", help="Where to write outside `record`.")
    args = parser.parse_args(argv)
    protocol = protocols.get(args.protocol)
    output = runs.current_run_dir() / "outputs" if runs.current_run_dir() else Path(args.output or ".")

    runs.log(model_ref=args.model, protocol=args.protocol)
    model, tokenizer = models.load(args.model)
    output.mkdir(parents=True, exist_ok=True)
    if args.protocol == "event-chance-revealed@1":
        beliefs = revealed(model, tokenizer, protocol.params)
    else:
        beliefs, metrics = ridge_probe(model, tokenizer, protocol.params)
        metrics.to_csv(output / "metrics.csv", index=False)
        print(metrics.to_string(index=False))
    beliefs.to_csv(output / "beliefs.csv", index=False)
    print(beliefs.to_string(index=False))


if __name__ == "__main__":
    main()
