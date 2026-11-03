from __future__ import annotations

import argparse
import csv
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_URL = "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"
DEFAULT_MODEL_ID = "Qwen/Qwen3-0.6B"
DEFAULT_PROMPT = "Write a short factual paragraph about the history of information technology."


def download_text(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "zipf-law-research/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8", errors="replace")


def read_source(url: str, input_path: str | None) -> str:
    if input_path:
        return Path(input_path).read_text(encoding="utf-8", errors="replace")
    return download_text(url)


def strip_gutenberg(text: str) -> str:
    start = re.search(r"\*\*\* START OF (?:THE )?PROJECT GUTENBERG EBOOK.*?\*\*\*", text, flags=re.IGNORECASE)
    end = re.search(r"\*\*\* END OF (?:THE )?PROJECT GUTENBERG EBOOK.*?\*\*\*", text, flags=re.IGNORECASE)
    if start and end and start.end() < end.start():
        return text[start.end():end.start()]
    return text


def word_tokens(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", text.lower(), flags=re.UNICODE)


def character_tokens(text: str) -> list[str]:
    return [character for character in text.lower() if character.isalpha()]


def ranked_counts(tokens: list[str]) -> list[tuple[int, str, int]]:
    counts = Counter(tokens)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [(rank, token, count) for rank, (token, count) in enumerate(ordered, start=1)]


def log_linear_fit(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    log_x = np.log(np.asarray(x, dtype=float))
    log_y = np.log(np.asarray(y, dtype=float))
    design = np.column_stack((np.ones_like(log_x), log_x))
    beta = np.linalg.lstsq(design, log_y, rcond=None)[0]
    fitted_log_y = design @ beta
    residuals = log_y - fitted_log_y
    total = np.sum((log_y - np.mean(log_y)) ** 2)
    r_squared = float(1.0 - np.sum(residuals**2) / total) if total > 0 else float("nan")
    return {
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "r_squared": r_squared,
        "rmse_log": float(np.sqrt(np.mean(residuals**2))),
    }


def fit_rank_value(values: list[int] | np.ndarray, min_rank: int = 1, max_rank: int | None = None) -> dict[str, object]:
    values_array = np.asarray(values, dtype=float)
    ranks = np.arange(1, len(values_array) + 1, dtype=float)
    fit_mask = (ranks >= min_rank) & (values_array > 0)
    if max_rank is not None:
        fit_mask &= ranks <= max_rank
    if not np.any(fit_mask):
        raise ValueError("The selected rank interval contains no positive values")
    fit = log_linear_fit(ranks[fit_mask], values_array[fit_mask])
    alpha = float(-fit["slope"])
    scale = float(np.exp(fit["intercept"]))
    fitted = scale * np.power(ranks, -alpha)
    probabilities = values_array / np.sum(values_array)
    fitted_probabilities = fitted / np.sum(fitted)
    positive = probabilities > 0
    kl = float(np.sum(probabilities[positive] * np.log(probabilities[positive] / fitted_probabilities[positive])))
    return {
        "alpha": alpha,
        "scale": scale,
        "r_squared": float(fit["r_squared"]),
        "rmse_log": float(fit["rmse_log"]),
        "kl": kl,
        "fit_rank_min": int(min_rank),
        "fit_rank_max": int(max_rank) if max_rank is not None else int(len(values_array)),
        "ranks": ranks,
        "values": values_array,
        "fitted": fitted,
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_rank_table(path: Path, ranked: list[tuple[int, str, int]], fit: dict[str, object]) -> None:
    ranks = np.asarray(fit["ranks"], dtype=float)
    values = np.asarray(fit["values"], dtype=float)
    fitted = np.asarray(fit["fitted"], dtype=float)
    rows = []
    fit_min = int(fit["fit_rank_min"])
    fit_max = int(fit["fit_rank_max"])
    for index, (rank, item, value) in enumerate(ranked):
        rows.append(
            {
                "rank": rank,
                "item": item,
                "frequency": value,
                "log_rank": float(np.log(ranks[index])),
                "log_frequency": float(np.log(values[index])),
                "fitted_frequency": float(fitted[index]),
                "log_residual": float(np.log(values[index]) - np.log(fitted[index])),
                "in_fit": int(fit_min <= rank <= fit_max),
            }
        )
    write_csv(
        path,
        [
            "rank",
            "item",
            "frequency",
            "log_rank",
            "log_frequency",
            "fitted_frequency",
            "log_residual",
            "in_fit",
        ],
        rows,
    )


def plot_rank_fit(path: Path, title: str, fit: dict[str, object]) -> None:
    ranks = np.asarray(fit["ranks"], dtype=float)
    values = np.asarray(fit["values"], dtype=float)
    fitted = np.asarray(fit["fitted"], dtype=float)
    plt.figure(figsize=(7.2, 5.4))
    plt.loglog(ranks, values, ".", markersize=3.5, alpha=0.7, label="Observed")
    plt.loglog(ranks, fitted, linewidth=2.0, label=rf"Fit: $\alpha={fit['alpha']:.4f}$")
    plt.xlabel("Rank r")
    plt.ylabel("Value")
    plt.title(title)
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def heaps_curve(tokens: list[str], points: int) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    n = len(tokens)
    if n < 2:
        raise ValueError("The source contains fewer than two tokens")
    sample_sizes = np.unique(np.geomspace(2, n, max(2, points)).astype(int))
    seen: set[str] = set()
    values = []
    cursor = 0
    for sample_size in sample_sizes:
        seen.update(tokens[cursor:sample_size])
        cursor = sample_size
        values.append(len(seen))
    fit = log_linear_fit(sample_sizes, np.asarray(values, dtype=float))
    return sample_sizes, np.asarray(values, dtype=float), fit


def save_heaps(path: Path, sample_sizes: np.ndarray, values: np.ndarray, fit: dict[str, float]) -> None:
    fitted = np.exp(fit["intercept"]) * np.power(sample_sizes, fit["slope"])
    rows = [
        {
            "tokens": int(sample_size),
            "types": int(value),
            "fitted_types": float(fitted_value),
        }
        for sample_size, value, fitted_value in zip(sample_sizes, values, fitted)
    ]
    write_csv(path, ["tokens", "types", "fitted_types"], rows)


def plot_heaps(path: Path, sample_sizes: np.ndarray, values: np.ndarray, fit: dict[str, float]) -> None:
    fitted = np.exp(fit["intercept"]) * np.power(sample_sizes, fit["slope"])
    plt.figure(figsize=(7.2, 5.4))
    plt.loglog(sample_sizes, values, "o", markersize=4, label="Observed")
    plt.loglog(sample_sizes, fitted, linewidth=2.0, label=rf"Fit: $\beta={fit['slope']:.4f}$")
    plt.xlabel("Tokens n")
    plt.ylabel("Vocabulary V(n)")
    plt.title("Heaps-style vocabulary growth")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def load_qwen3_model(model_id: str, use_4bit: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    load_kwargs = {"trust_remote_code": True}
    if use_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError("Qwen3 4-bit loading requires CUDA")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        load_kwargs.update(
            {
                "quantization_config": quantization_config,
                "torch_dtype": torch.float16,
                "device_map": "auto",
            }
        )
    else:
        load_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
        if torch.cuda.is_available():
            load_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()
    return tokenizer, model, torch


def model_input_device(model, torch):
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def format_chat_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt


def generate_qwen3_text(tokenizer, model, torch, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
    formatted = format_chat_prompt(tokenizer, prompt)
    device = model_input_device(model, torch)
    encoded = tokenizer(formatted, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "temperature": temperature,
        "top_p": top_p,
        "pad_token_id": tokenizer.eos_token_id,
    }
    with torch.no_grad():
        generated = model.generate(**encoded, **generation_kwargs)
    new_tokens = generated[0, encoded["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def evaluate_language_text(text: str, min_rank: int, max_rank: int | None) -> dict[str, object]:
    words = word_tokens(text)
    characters = character_tokens(text)
    if not words or not characters:
        raise ValueError("The text does not contain analyzable alphabetic content")
    word_ranked = ranked_counts(words)
    character_ranked = ranked_counts(characters)
    word_fit = fit_rank_value([row[2] for row in word_ranked], min_rank, max_rank)
    character_fit = fit_rank_value([row[2] for row in character_ranked], min_rank, max_rank)
    return {
        "word_tokens": len(words),
        "word_types": len(word_ranked),
        "word_alpha": float(word_fit["alpha"]),
        "word_r_squared": float(word_fit["r_squared"]),
        "word_kl": float(word_fit["kl"]),
        "character_tokens": len(characters),
        "character_types": len(character_ranked),
        "character_alpha": float(character_fit["alpha"]),
        "character_r_squared": float(character_fit["r_squared"]),
        "character_kl": float(character_fit["kl"]),
    }


def parse_temperatures(value: str) -> list[float]:
    temperatures = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not temperatures or any(temperature <= 0 for temperature in temperatures):
        raise ValueError("temperatures must be positive comma-separated numbers")
    return temperatures


def plot_llm_comparison(path: Path, human_metrics: dict[str, object], rows: list[dict[str, object]]) -> None:
    generated = [row for row in rows if row["source_type"] == "qwen3"]
    if not generated:
        return
    temperatures = sorted({float(row["temperature"]) for row in generated})
    metrics = [
        ("word_alpha", "Word alpha"),
        ("character_alpha", "Character alpha"),
        ("word_r_squared", "Word log-log R2"),
        ("character_r_squared", "Character log-log R2"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for axis, (metric, title) in zip(axes.ravel(), metrics):
        means = []
        stds = []
        for temperature in temperatures:
            values = [float(row[metric]) for row in generated if float(row["temperature"]) == temperature]
            means.append(float(np.mean(values)))
            stds.append(float(np.std(values)))
        axis.errorbar(temperatures, means, yerr=stds, marker="o", linewidth=2.0, capsize=4, label="Qwen3")
        human_value = float(human_metrics[metric])
        axis.axhline(human_value, linestyle="--", linewidth=1.5, label="Gutenberg")
        axis.set_title(title)
        axis.set_xlabel("Temperature")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle("Gutenberg and Qwen3 Zipf metrics")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run_qwen3_generation(
    output_dir: Path,
    human_metrics: dict[str, object],
    model_id: str,
    use_4bit: bool,
    prompt: str,
    samples_per_temperature: int,
    temperatures: list[float],
    max_new_tokens: int,
    top_p: float,
    min_rank: int,
    max_rank: int | None,
) -> list[dict[str, object]]:
    tokenizer, model, torch = load_qwen3_model(model_id, use_4bit)
    rows: list[dict[str, object]] = []
    for temperature in temperatures:
        for sample_index in range(samples_per_temperature):
            generated_text = generate_qwen3_text(tokenizer, model, torch, prompt, max_new_tokens, temperature, top_p)
            generated_path = output_dir / f"qwen3_{model_id.replace('/', '_')}_t{temperature:.2f}_s{sample_index + 1}.txt"
            generated_path.write_text(generated_text, encoding="utf-8")
            metrics = evaluate_language_text(generated_text, min_rank, max_rank)
            rows.append(
                {
                    "source_type": "qwen3",
                    "model_id": model_id,
                    "quantization": "4bit_nf4" if use_4bit else "full_precision",
                    "temperature": temperature,
                    "sample": sample_index + 1,
                    **metrics,
                }
            )
    fieldnames = [
        "source_type",
        "model_id",
        "quantization",
        "temperature",
        "sample",
        "word_tokens",
        "word_types",
        "word_alpha",
        "word_r_squared",
        "word_kl",
        "character_tokens",
        "character_types",
        "character_alpha",
        "character_r_squared",
        "character_kl",
    ]
    write_csv(output_dir / "qwen3_zipf_comparison.csv", fieldnames, rows)
    plot_llm_comparison(output_dir / "qwen3_zipf_comparison.png", human_metrics, rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--input")
    parser.add_argument("--output-dir", default="results_language")
    parser.add_argument("--fit-min-rank", type=int, default=1)
    parser.add_argument("--fit-max-rank", type=int, default=0)
    parser.add_argument("--heaps-points", type=int, default=32)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--generate-samples", type=int, default=0)
    parser.add_argument("--temperatures", default="0.2,0.7,1.0")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--full-precision", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    text = strip_gutenberg(read_source(args.url, args.input))
    words = word_tokens(text)
    characters = character_tokens(text)
    if not words or not characters:
        raise ValueError("The source does not contain analyzable alphabetic text")

    max_rank = args.fit_max_rank if args.fit_max_rank > 0 else None
    word_ranked = ranked_counts(words)
    character_ranked = ranked_counts(characters)
    word_fit = fit_rank_value([row[2] for row in word_ranked], args.fit_min_rank, max_rank)
    character_fit = fit_rank_value([row[2] for row in character_ranked], args.fit_min_rank, max_rank)

    save_rank_table(output_dir / "word_rank_frequency.csv", word_ranked, word_fit)
    save_rank_table(output_dir / "character_rank_frequency.csv", character_ranked, character_fit)
    plot_rank_fit(output_dir / "word_zipf_loglog.png", "Zipf language law: words", word_fit)
    plot_rank_fit(output_dir / "character_zipf_loglog.png", "Zipf language law: characters", character_fit)

    sample_sizes, vocabulary, heaps_fit = heaps_curve(words, args.heaps_points)
    save_heaps(output_dir / "heaps_curve.csv", sample_sizes, vocabulary, heaps_fit)
    plot_heaps(output_dir / "heaps_loglog.png", sample_sizes, vocabulary, heaps_fit)

    human_metrics = evaluate_language_text(text, args.fit_min_rank, max_rank)
    qwen3_rows: list[dict[str, object]] = []
    if args.generate_samples > 0:
        temperatures = parse_temperatures(args.temperatures)
        qwen3_rows = run_qwen3_generation(
            output_dir,
            human_metrics,
            args.model_id,
            not args.full_precision,
            args.prompt,
            args.generate_samples,
            temperatures,
            args.max_new_tokens,
            args.top_p,
            args.fit_min_rank,
            max_rank,
        )

    results = {
        "source": args.input if args.input else args.url,
        "word": {
            "tokens": len(words),
            "types": len(word_ranked),
            "alpha": word_fit["alpha"],
            "scale": word_fit["scale"],
            "r_squared": word_fit["r_squared"],
            "rmse_log": word_fit["rmse_log"],
            "kl": word_fit["kl"],
            "fit_rank_min": word_fit["fit_rank_min"],
            "fit_rank_max": word_fit["fit_rank_max"],
        },
        "character": {
            "tokens": len(characters),
            "types": len(character_ranked),
            "alpha": character_fit["alpha"],
            "scale": character_fit["scale"],
            "r_squared": character_fit["r_squared"],
            "rmse_log": character_fit["rmse_log"],
            "kl": character_fit["kl"],
            "fit_rank_min": character_fit["fit_rank_min"],
            "fit_rank_max": character_fit["fit_rank_max"],
        },
        "heaps": {
            "beta": heaps_fit["slope"],
            "scale": float(np.exp(heaps_fit["intercept"])),
            "r_squared": heaps_fit["r_squared"],
            "rmse_log": heaps_fit["rmse_log"],
        },
        "qwen3_generation": {
            "model_id": args.model_id,
            "quantization": "4bit_nf4" if not args.full_precision else "full_precision",
            "samples_per_temperature": args.generate_samples,
            "temperatures": parse_temperatures(args.temperatures) if args.generate_samples > 0 else [],
            "rows": qwen3_rows,
        },
    }
    (output_dir / "language_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

