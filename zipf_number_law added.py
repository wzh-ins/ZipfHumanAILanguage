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
FEATURE_NAMES = ["word_length", "log_frequency", "vowel_ratio", "unique_ratio", "position"]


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


def fit_rank_value(values: list[float] | np.ndarray, min_rank: int = 1, max_rank: int | None = None) -> dict[str, object]:
    values_array = np.asarray(values, dtype=float)
    ranks = np.arange(1, len(values_array) + 1, dtype=float)
    fit_mask = (ranks >= min_rank) & np.isfinite(values_array) & (values_array > 0)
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


def save_rank_table(path: Path, values: np.ndarray, fit: dict[str, object], label: str) -> None:
    ranks = np.asarray(fit["ranks"], dtype=float)
    fitted = np.asarray(fit["fitted"], dtype=float)
    rows = []
    fit_min = int(fit["fit_rank_min"])
    fit_max = int(fit["fit_rank_max"])
    for rank, value, fitted_value in zip(ranks, values, fitted):
        rows.append(
            {
                "rank": int(rank),
                label: float(value),
                "log_rank": float(np.log(rank)),
                "log_value": float(np.log(value)) if value > 0 else float("-inf"),
                "fitted_value": float(fitted_value),
                "log_residual": float(np.log(value) - np.log(fitted_value)) if value > 0 else float("nan"),
                "in_fit": int(fit_min <= rank <= fit_max),
            }
        )
    write_csv(path, ["rank", label, "log_rank", "log_value", "fitted_value", "log_residual", "in_fit"], rows)


def plot_rank_fit(path: Path, title: str, value_label: str, fit: dict[str, object]) -> None:
    ranks = np.asarray(fit["ranks"], dtype=float)
    values = np.asarray(fit["values"], dtype=float)
    fitted = np.asarray(fit["fitted"], dtype=float)
    plt.figure(figsize=(7.2, 5.4))
    plt.loglog(ranks, values, ".", markersize=4, alpha=0.72, label="Observed")
    plt.loglog(ranks, fitted, linewidth=2.0, label=rf"Fit: $\alpha={fit['alpha']:.4f}$")
    plt.xlabel("Rank r")
    plt.ylabel(value_label)
    plt.title(title)
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def lexical_matrix(tokens: list[str], counts: Counter[str], max_tokens: int) -> np.ndarray:
    selected = tokens[:max_tokens]
    total = max(1, len(selected) - 1)
    vowels = set("aeiou")
    rows = []
    for index, token in enumerate(selected):
        length = len(token)
        rows.append(
            [
                float(length),
                float(np.log1p(counts[token])),
                float(sum(character in vowels for character in token) / max(1, length)),
                float(len(set(token)) / max(1, length)),
                float(index / total),
            ]
        )
    matrix = np.asarray(rows, dtype=float)
    means = matrix.mean(axis=0)
    scales = matrix.std(axis=0)
    scales[scales == 0] = 1.0
    return (matrix - means) / scales


def load_matrix(path: str) -> np.ndarray:
    source = Path(path)
    if source.suffix.lower() == ".npy":
        matrix = np.load(source)
    else:
        matrix = np.loadtxt(source, delimiter=",", ndmin=2)
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or min(matrix.shape) < 2:
        raise ValueError("The matrix must be two-dimensional with at least two rows and columns")
    return matrix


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


def resolve_layer_indices(specification: str, count: int) -> list[int]:
    value = specification.strip().lower()
    if value in {"all", "*"}:
        return list(range(count))
    if value in {"last", "-1"}:
        return [count - 1]
    indices = []
    for part in specification.split(","):
        index = int(part.strip())
        if index < 0:
            index += count
        if not 0 <= index < count:
            raise ValueError(f"layer index {index} is outside [0, {count - 1}]")
        if index not in indices:
            indices.append(index)
    if not indices:
        raise ValueError("layer-indices must not be empty")
    return indices


def qwen3_hidden_state_matrices(
    text: str,
    model_id: str,
    max_tokens: int,
    layer_indices: str,
    use_4bit: bool,
    center_hidden_states: bool,
) -> tuple[dict[int, np.ndarray], dict[str, object]]:
    tokenizer, model, torch = load_qwen3_model(model_id, use_4bit)
    device = model_input_device(model, torch)
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        outputs = model(**encoded, output_hidden_states=True, use_cache=False)
    hidden_states = outputs.hidden_states
    if hidden_states is None:
        raise ValueError("The selected model does not return hidden states")
    selected_layers = resolve_layer_indices(layer_indices, len(hidden_states))
    matrices = {}
    for layer in selected_layers:
        matrix = hidden_states[layer][0].detach().float().cpu().numpy()
        if center_hidden_states:
            matrix = matrix - matrix.mean(axis=0, keepdims=True)
        matrices[layer] = matrix
    metadata = {
        "model_id": model_id,
        "quantization": "4bit_nf4" if use_4bit else "full_precision",
        "hidden_state_count": len(hidden_states),
        "selected_layers": selected_layers,
        "center_hidden_states": center_hidden_states,
        "token_count": int(next(iter(matrices.values())).shape[0]),
        "hidden_size": int(next(iter(matrices.values())).shape[1]),
    }
    return matrices, metadata


def save_matrix(path: Path, matrix: np.ndarray, names: list[str] | None = None) -> None:
    header = ",".join(names) if names and len(names) == matrix.shape[1] else ",".join(f"d_{index + 1}" for index in range(matrix.shape[1]))
    np.savetxt(path, matrix, delimiter=",", header=header, comments="")


def save_components(output_dir: Path, u: np.ndarray, singular_values: np.ndarray, vt: np.ndarray, prefix: str = "") -> None:
    save_matrix(output_dir / f"{prefix}u_matrix.csv", u)
    save_matrix(output_dir / f"{prefix}sigma_matrix.csv", np.diag(singular_values))
    save_matrix(output_dir / f"{prefix}vt_matrix.csv", vt)


def save_spectrum(path: Path, singular_values: np.ndarray) -> None:
    eigenvalues = np.square(singular_values)
    total = np.sum(eigenvalues)
    rows = []
    cumulative = 0.0
    for rank, (singular_value, eigenvalue) in enumerate(zip(singular_values, eigenvalues), start=1):
        share = float(eigenvalue / total) if total > 0 else float("nan")
        cumulative += share
        rows.append(
            {
                "rank": rank,
                "singular_value": float(singular_value),
                "eigenvalue": float(eigenvalue),
                "energy_share": share,
                "cumulative_energy": cumulative,
            }
        )
    write_csv(path, ["rank", "singular_value", "eigenvalue", "energy_share", "cumulative_energy"], rows)


def analyze_matrix(matrix: np.ndarray, min_rank: int, max_rank: int | None) -> dict[str, object]:
    l2_values = np.sort(np.linalg.norm(matrix, axis=1))[::-1]
    u, singular_values, vt = np.linalg.svd(matrix, full_matrices=False)
    l2_fit = fit_rank_value(l2_values, min_rank, max_rank)
    svd_fit = fit_rank_value(singular_values, min_rank, max_rank)
    energy = np.square(singular_values)
    energy_probabilities = energy / np.sum(energy)
    positive = energy_probabilities > 0
    effective_rank = float(np.exp(-np.sum(energy_probabilities[positive] * np.log(energy_probabilities[positive]))))
    return {
        "l2_values": l2_values,
        "singular_values": singular_values,
        "u": u,
        "vt": vt,
        "l2_fit": l2_fit,
        "svd_fit": svd_fit,
        "effective_rank": effective_rank,
        "top_singular_energy": float(energy_probabilities[0]),
    }


def save_layerwise_metrics(output_dir: Path, layer_analyses: dict[int, dict[str, object]]) -> None:
    metric_rows = []
    spectrum_rows = []
    for layer, analysis in layer_analyses.items():
        l2_fit = analysis["l2_fit"]
        svd_fit = analysis["svd_fit"]
        singular_values = np.asarray(analysis["singular_values"], dtype=float)
        metric_rows.append(
            {
                "layer": layer,
                "rows": int(len(analysis["l2_values"])),
                "columns": int(analysis["u"].shape[1]),
                "l2_alpha": float(l2_fit["alpha"]),
                "l2_r_squared": float(l2_fit["r_squared"]),
                "l2_kl": float(l2_fit["kl"]),
                "svd_alpha": float(svd_fit["alpha"]),
                "svd_r_squared": float(svd_fit["r_squared"]),
                "svd_kl": float(svd_fit["kl"]),
                "effective_rank": float(analysis["effective_rank"]),
                "top_singular_energy": float(analysis["top_singular_energy"]),
            }
        )
        eigenvalues = np.square(singular_values)
        shares = eigenvalues / np.sum(eigenvalues)
        for rank, (singular_value, eigenvalue, share) in enumerate(zip(singular_values, eigenvalues, shares), start=1):
            spectrum_rows.append(
                {
                    "layer": layer,
                    "rank": rank,
                    "singular_value": float(singular_value),
                    "eigenvalue": float(eigenvalue),
                    "energy_share": float(share),
                }
            )
    write_csv(
        output_dir / "qwen3_layer_metrics.csv",
        [
            "layer",
            "rows",
            "columns",
            "l2_alpha",
            "l2_r_squared",
            "l2_kl",
            "svd_alpha",
            "svd_r_squared",
            "svd_kl",
            "effective_rank",
            "top_singular_energy",
        ],
        metric_rows,
    )
    write_csv(output_dir / "qwen3_layer_singular_values.csv", ["layer", "rank", "singular_value", "eigenvalue", "energy_share"], spectrum_rows)


def plot_layerwise_metrics(path: Path, layer_analyses: dict[int, dict[str, object]]) -> None:
    layers = sorted(layer_analyses)
    values = {
        "L2 alpha": [float(layer_analyses[layer]["l2_fit"]["alpha"]) for layer in layers],
        "SVD alpha": [float(layer_analyses[layer]["svd_fit"]["alpha"]) for layer in layers],
        "L2 R2": [float(layer_analyses[layer]["l2_fit"]["r_squared"]) for layer in layers],
        "SVD R2": [float(layer_analyses[layer]["svd_fit"]["r_squared"]) for layer in layers],
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for axis, (label, series) in zip(axes.ravel(), values.items()):
        axis.plot(layers, series, marker="o", linewidth=1.8)
        axis.set_title(label)
        axis.set_xlabel("Hidden-state layer")
        axis.grid(alpha=0.25)
    fig.suptitle("Qwen3 layer-wise Zipf-style number-law metrics")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_layerwise_spectra(path: Path, layer_analyses: dict[int, dict[str, object]]) -> None:
    plt.figure(figsize=(7.5, 5.5))
    for layer in sorted(layer_analyses):
        singular_values = np.asarray(layer_analyses[layer]["singular_values"], dtype=float)
        energy = np.square(singular_values)
        energy = energy / np.sum(energy)
        ranks = np.arange(1, len(energy) + 1)
        plt.loglog(ranks, energy, linewidth=1.6, label=f"Layer {layer}")
    plt.xlabel("Rank r")
    plt.ylabel("Normalized spectral energy")
    plt.title("Qwen3 layer-wise singular-value spectra")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def monkey_typing_words(n_chars: int, alphabet_size: int, space_probability: float, seed: int) -> list[str]:
    if not 1 <= alphabet_size <= 26:
        raise ValueError("alphabet_size must be between 1 and 26")
    if not 0 < space_probability < 1:
        raise ValueError("space_probability must lie in (0, 1)")
    rng = np.random.default_rng(seed)
    alphabet = np.array(list("abcdefghijklmnopqrstuvwxyz"[:alphabet_size]) + [" "])
    probabilities = np.full(alphabet_size + 1, (1.0 - space_probability) / alphabet_size)
    probabilities[-1] = space_probability
    generated = rng.choice(alphabet, size=n_chars, p=probabilities)
    return re.findall(r"[a-z]+", "".join(generated.tolist()))


def monkey_theoretical_alpha(alphabet_size: int, space_probability: float) -> float:
    return float(1.0 - np.log(1.0 - space_probability) / np.log(alphabet_size))


def monkey_theory_rows(alphabet_size: int, space_probability: float, maximum_length: int) -> list[dict[str, object]]:
    rows = []
    rank_start = 1
    for length in range(1, maximum_length + 1):
        count = alphabet_size**length
        rank_end = rank_start + count - 1
        probability = space_probability * ((1.0 - space_probability) / alphabet_size) ** length
        rank_mid = 0.5 * (rank_start + rank_end)
        rows.append(
            {
                "length": length,
                "rank_start": rank_start,
                "rank_end": rank_end,
                "rank_mid": rank_mid,
                "probability": probability,
            }
        )
        rank_start = rank_end + 1
    return rows


def monkey_experiment(output_dir: Path, n_chars: int, seed: int) -> list[dict[str, object]]:
    configurations = [(5, 0.10), (5, 0.18), (5, 0.25), (26, 0.10), (26, 0.18)]
    rows = []
    for index, (alphabet_size, space_probability) in enumerate(configurations):
        tokens = monkey_typing_words(n_chars, alphabet_size, space_probability, seed + index)
        counts = Counter(tokens)
        values = np.asarray(sorted(counts.values(), reverse=True), dtype=float)
        fit = fit_rank_value(values)
        rows.append(
            {
                "alphabet_size": alphabet_size,
                "space_probability": space_probability,
                "tokens": len(tokens),
                "types": len(values),
                "alpha_observed": float(fit["alpha"]),
                "r_squared_observed": float(fit["r_squared"]),
                "kl_observed": float(fit["kl"]),
                "alpha_theoretical": monkey_theoretical_alpha(alphabet_size, space_probability),
            }
        )
    write_csv(
        output_dir / "monkey_typing_results.csv",
        [
            "alphabet_size",
            "space_probability",
            "tokens",
            "types",
            "alpha_observed",
            "r_squared_observed",
            "kl_observed",
            "alpha_theoretical",
        ],
        rows,
    )
    theory = monkey_theory_rows(5, 0.18, 8)
    write_csv(output_dir / "monkey_typing_theory.csv", list(theory[0].keys()), theory)
    return rows


def random_matrix_experiment(output_dir: Path, rows: int, columns: int, repetitions: int, seed: int) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    results = []
    for repetition in range(repetitions):
        matrix = rng.normal(size=(rows, columns))
        l2_values = np.sort(np.linalg.norm(matrix, axis=1))[::-1]
        singular_values = np.linalg.svd(matrix, full_matrices=False, compute_uv=False)
        l2_fit = fit_rank_value(l2_values)
        svd_fit = fit_rank_value(singular_values)
        results.append(
            {
                "repetition": repetition + 1,
                "l2_alpha": float(l2_fit["alpha"]),
                "l2_r_squared": float(l2_fit["r_squared"]),
                "l2_kl": float(l2_fit["kl"]),
                "svd_alpha": float(svd_fit["alpha"]),
                "svd_r_squared": float(svd_fit["r_squared"]),
                "svd_kl": float(svd_fit["kl"]),
            }
        )
    write_csv(
        output_dir / "random_matrix_results.csv",
        ["repetition", "l2_alpha", "l2_r_squared", "l2_kl", "svd_alpha", "svd_r_squared", "svd_kl"],
        results,
    )
    return results


def plot_null_comparison(path: Path, random_results: list[dict[str, object]], l2_fit: dict[str, object], svd_fit: dict[str, object]) -> None:
    random_l2 = [row["l2_r_squared"] for row in random_results]
    random_svd = [row["svd_r_squared"] for row in random_results]
    observed = [float(l2_fit["r_squared"]), float(svd_fit["r_squared"])]
    random_mean = [float(np.mean(random_l2)), float(np.mean(random_svd))]
    random_std = [float(np.std(random_l2)), float(np.std(random_svd))]
    positions = np.arange(2)
    plt.figure(figsize=(7.2, 5.4))
    plt.bar(positions - 0.18, observed, width=0.36, label="Text-derived matrix")
    plt.bar(positions + 0.18, random_mean, width=0.36, yerr=random_std, capsize=4, label="Random matrix")
    plt.xticks(positions, ["L2", "SVD"])
    plt.ylabel("Log-log R2")
    plt.title("Text-derived and random-matrix rank-value fits")
    plt.ylim(0, 1.05)
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def save_primary_outputs(output_dir: Path, analysis: dict[str, object], matrix: np.ndarray, matrix_names: list[str] | None, save_matrix_flag: bool, save_components_flag: bool) -> None:
    save_rank_table(output_dir / "l2_rank_value.csv", np.asarray(analysis["l2_values"]), analysis["l2_fit"], "l2_norm")
    save_rank_table(output_dir / "singular_value_rank.csv", np.asarray(analysis["singular_values"]), analysis["svd_fit"], "singular_value")
    save_spectrum(output_dir / "spectrum_summary.csv", np.asarray(analysis["singular_values"]))
    plot_rank_fit(output_dir / "l2_zipf_loglog.png", "Zipf-style number law: token-wise L2 norms", "L2 norm", analysis["l2_fit"])
    plot_rank_fit(output_dir / "svd_zipf_loglog.png", "Zipf-style number law: singular values", "Singular value", analysis["svd_fit"])
    if save_matrix_flag:
        save_matrix(output_dir / "representation_matrix.csv", matrix, matrix_names)
    if save_components_flag:
        save_components(output_dir, analysis["u"], np.asarray(analysis["singular_values"]), analysis["vt"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--input")
    parser.add_argument("--output-dir", default="results_number")
    parser.add_argument("--representation", choices=["lexical", "model", "matrix"], default="lexical")
    parser.add_argument("--matrix-path")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--layer-indices", default="last")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--fit-min-rank", type=int, default=1)
    parser.add_argument("--fit-max-rank", type=int, default=0)
    parser.add_argument("--center-hidden-states", action="store_true")
    parser.add_argument("--full-precision", action="store_true")
    parser.add_argument("--save-matrix", action="store_true")
    parser.add_argument("--save-components", action="store_true")
    parser.add_argument("--save-layer-matrices", action="store_true")
    parser.add_argument("--monkey-chars", type=int, default=120000)
    parser.add_argument("--monkey-seed", type=int, default=17)
    parser.add_argument("--random-rows", type=int, default=2000)
    parser.add_argument("--random-columns", type=int, default=8)
    parser.add_argument("--random-repetitions", type=int, default=5)
    args = parser.parse_args()

    if args.matrix_path and args.representation == "model":
        raise ValueError("matrix-path and model representation cannot be used together")
    if args.matrix_path and args.representation == "lexical":
        args.representation = "matrix"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    text = strip_gutenberg(read_source(args.url, args.input))
    tokens = word_tokens(text)
    if len(tokens) < 2:
        raise ValueError("The source contains fewer than two analyzable words")
    counts = Counter(tokens)
    max_rank = args.fit_max_rank if args.fit_max_rank > 0 else None

    layer_matrices: dict[int, np.ndarray] = {}
    model_metadata: dict[str, object] = {}
    if args.representation == "model":
        layer_matrices, model_metadata = qwen3_hidden_state_matrices(
            text,
            args.model_id,
            args.max_tokens,
            args.layer_indices,
            not args.full_precision,
            args.center_hidden_states,
        )
        primary_layer = max(layer_matrices)
        matrix = layer_matrices[primary_layer]
        matrix_source = f"Qwen3 hidden states: {args.model_id}"
        matrix_names = None
    elif args.representation == "matrix":
        if not args.matrix_path:
            raise ValueError("matrix representation requires matrix-path")
        matrix = load_matrix(args.matrix_path)
        primary_layer = None
        matrix_source = args.matrix_path
        matrix_names = None
    else:
        matrix = lexical_matrix(tokens, counts, args.max_tokens)
        primary_layer = None
        matrix_source = "standardized lexical feature matrix"
        matrix_names = FEATURE_NAMES

    if matrix.shape[0] < 2 or matrix.shape[1] < 2:
        raise ValueError("The representation matrix must have at least two rows and columns")

    analysis = analyze_matrix(matrix, args.fit_min_rank, max_rank)
    save_primary_outputs(output_dir, analysis, matrix, matrix_names, args.save_matrix or args.representation == "lexical", args.save_components)

    layer_rows = []
    if args.representation == "model":
        layer_analyses = {}
        for layer, layer_matrix in layer_matrices.items():
            layer_analysis = analyze_matrix(layer_matrix, args.fit_min_rank, max_rank)
            layer_analyses[layer] = layer_analysis
            if args.save_layer_matrices:
                save_matrix(output_dir / f"qwen3_layer_{layer:03d}_matrix.csv", layer_matrix)
        save_layerwise_metrics(output_dir, layer_analyses)
        plot_layerwise_metrics(output_dir / "qwen3_layer_metrics.png", layer_analyses)
        plot_layerwise_spectra(output_dir / "qwen3_layer_spectra.png", layer_analyses)
        layer_rows = [
            {
                "layer": layer,
                "l2_alpha": float(layer_analyses[layer]["l2_fit"]["alpha"]),
                "l2_r_squared": float(layer_analyses[layer]["l2_fit"]["r_squared"]),
                "l2_kl": float(layer_analyses[layer]["l2_fit"]["kl"]),
                "svd_alpha": float(layer_analyses[layer]["svd_fit"]["alpha"]),
                "svd_r_squared": float(layer_analyses[layer]["svd_fit"]["r_squared"]),
                "svd_kl": float(layer_analyses[layer]["svd_fit"]["kl"]),
                "effective_rank": float(layer_analyses[layer]["effective_rank"]),
                "top_singular_energy": float(layer_analyses[layer]["top_singular_energy"]),
            }
            for layer in sorted(layer_analyses)
        ]

    monkey_results = monkey_experiment(output_dir, args.monkey_chars, args.monkey_seed)
    random_results = random_matrix_experiment(output_dir, args.random_rows, args.random_columns, args.random_repetitions, args.monkey_seed + 1000)
    plot_null_comparison(output_dir / "random_matrix_comparison.png", random_results, analysis["l2_fit"], analysis["svd_fit"])

    results = {
        "source": args.input if args.input else args.url,
        "representation": args.representation,
        "matrix_source": matrix_source,
        "matrix_shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "primary_layer": primary_layer,
        "l2": {
            "alpha": analysis["l2_fit"]["alpha"],
            "scale": analysis["l2_fit"]["scale"],
            "r_squared": analysis["l2_fit"]["r_squared"],
            "rmse_log": analysis["l2_fit"]["rmse_log"],
            "kl": analysis["l2_fit"]["kl"],
            "fit_rank_min": analysis["l2_fit"]["fit_rank_min"],
            "fit_rank_max": analysis["l2_fit"]["fit_rank_max"],
        },
        "svd": {
            "rank": int(len(analysis["singular_values"])),
            "alpha": analysis["svd_fit"]["alpha"],
            "scale": analysis["svd_fit"]["scale"],
            "r_squared": analysis["svd_fit"]["r_squared"],
            "rmse_log": analysis["svd_fit"]["rmse_log"],
            "kl": analysis["svd_fit"]["kl"],
            "fit_rank_min": analysis["svd_fit"]["fit_rank_min"],
            "fit_rank_max": analysis["svd_fit"]["fit_rank_max"],
            "effective_rank": analysis["effective_rank"],
            "top_singular_energy": analysis["top_singular_energy"],
        },
        "qwen3": {
            **model_metadata,
            "layer_metrics": layer_rows,
        },
        "monkey_typing": monkey_results,
        "random_matrix": random_results,
    }
    (output_dir / "number_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

