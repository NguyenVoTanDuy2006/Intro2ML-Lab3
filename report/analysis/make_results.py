"""Rebuild the report figures and compute statistics from saved run artifacts.

Use the output/ snapshot from train-ocr/sen commit
ea8aec3e700aa046e4197017cdda8e88ac5317d5:

    git archive ea8aec3e700aa046e4197017cdda8e88ac5317d5 output | tar -x -C <empty-dir>
    python report/analysis/make_results.py <empty-dir>/output --stats-only --iam-forms <IAM>/forms.txt

Statistics only read the saved predictions and use Python 3.10+.
Omit --stats-only to read the histories and regenerate figures with matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

FIGURES = Path(__file__).resolve().parents[1] / "figures"
RUNS = "checkpoints"
VARIANTS = ["M1", "M2", "M3", "M4-global", "M4-local"]
COMPARISONS = [
    ("M2", "M1"),
    ("M3", "M2"),
    ("M4-global", "M3"),
    ("M4-local", "M3"),
    ("M4-local", "M4-global"),
    ("M4-local", "M1"),
]
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
RESAMPLES = 10_000
PREVIEW: Path | None = None
SEED = 42


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def histories(output: Path) -> dict[str, list[tuple[int, float]]]:
    """Return ``(epoch, validation1 CER in percent)`` for every recognizer run."""
    series = {}
    for name, path in (
        ("M1", output / "baseline/M1/history.json"),
        ("M2", output / RUNS / "M2/history.json"),
        ("M3", output / RUNS / "M3/history.json"),
    ):
        series[name] = [(r["epoch"], 100 * r["validation_cer"]) for r in load_json(path)]
    for name, folder in (("M4-global", "global"), ("M4-local", "local")):
        rows = load_json(output / RUNS / "M4" / folder / "history.json")
        series[name] = [(r["epoch"], r["validation"]["cer"]) for r in rows]
    return series


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / name, metadata={"CreationDate": None})
    if PREVIEW is not None:
        fig.savefig(PREVIEW / Path(name).with_suffix(".png"), dpi=200)


def style_axis(ax) -> None:
    ax.grid(True, color="#e4e4e4", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def plot_learning_curves(series) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.ticker import NullLocator

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(3.5, 4.1))
    for name, color, style in (("M1", BLUE, "-"), ("M2", ORANGE, "--"), ("M3", AQUA, ":")):
        x, y = zip(*series[name])
        top.plot(x, y, color=color, linestyle=style, linewidth=1.2, label=name)
    top.set_ylim(4, 12)
    top.set_ylabel("CER trên validation1 (%)")
    top.set_title("(a) Các recognizer writer-independent", fontsize=8)
    top.legend(frameon=False, ncol=3)

    for name, color, style in (("M4-global", BLUE, "-"), ("M4-local", ORANGE, "-")):
        x, y = zip(*series[name])
        bottom.plot(
            x, y, color=color, linestyle=style, linewidth=0.9, label=name,
            alpha=1.0 if name == "M4-global" else 0.85,
        )
    bottom.set_yscale("log")
    bottom.set_yticks([5, 10, 20, 50, 100], ["5", "10", "20", "50", "100"])
    bottom.set_ylim(4, 140)
    bottom.yaxis.set_minor_locator(NullLocator())
    for epoch, color, label in ((19.5, ORANGE, "recal.\nlocal"), (119.5, BLUE, "recal. global")):
        bottom.axvline(epoch, color=color, linestyle="--", linewidth=0.7)
        bottom.text(epoch + 5, 33 if color == ORANGE else 75, label, fontsize=6, color=INK)
    bottom.set_ylabel("CER trên validation1 (%, log)")
    bottom.set_xlabel("Epoch")
    bottom.set_title("(b) Các recognizer có style adaptation", fontsize=8)
    bottom.legend(frameon=False, loc="upper right")

    for ax in (top, bottom):
        style_axis(ax)
    fig.tight_layout()
    save(fig, "fig_learning_curves.pdf")
    plt.close(fig)


def read_predictions(output: Path):
    lines: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    with (output / "benchmark/IAM/predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            lines[row["line_id"]][row["variant"]] = row
    return lines


def iam_form(line_id: str) -> str:
    return "-".join(line_id.split("-")[:2])


def read_iam_writers(path: Path) -> dict[str, str]:
    """Map IAM form IDs to writer IDs from the first two columns of forms.txt."""
    writers = {}
    for row in path.read_text(encoding="utf-8-sig").splitlines():
        row = row.strip()
        if row and not row.startswith("#"):
            form, writer, *_ = row.split()
            writers[form] = writer
    return writers


def cvl_writer(sample_key: str) -> str:
    return sample_key.rsplit("/", 1)[-1].split("-")[0]


def unit_totals(lines, unit):
    """Sum error counts per resampling unit (IAM form or CVL writer)."""
    keys = ("char_errors", "reference_chars", "word_errors", "reference_words")
    forms = defaultdict(lambda: {v: [0, 0, 0, 0] for v in VARIANTS})
    for line_id, by_variant in lines.items():
        form = unit(line_id)
        for variant in VARIANTS:
            for index, key in enumerate(keys):
                forms[form][variant][index] += int(by_variant[variant][key])
    return forms


def paired_bootstrap(forms):
    rng = random.Random(SEED)
    names = list(forms)

    def rates(sample):
        result = {}
        for variant in VARIANTS:
            ce, rc, we, rw = (sum(forms[f][variant][i] for f in sample) for i in range(4))
            result[variant] = (100 * ce / rc, 100 * we / rw)
        return result

    observed = rates(names)
    draws = {pair: ([], []) for pair in COMPARISONS}
    for _ in range(RESAMPLES):
        sampled = rates(rng.choices(names, k=len(names)))
        for a, b in COMPARISONS:
            for metric in (0, 1):
                draws[(a, b)][metric].append(sampled[a][metric] - sampled[b][metric])
    summary = {}
    for a, b in COMPARISONS:
        summary[(a, b)] = []
        for metric in (0, 1):
            ordered = sorted(draws[(a, b)][metric])
            summary[(a, b)].append((
                observed[a][metric] - observed[b][metric],
                ordered[int(0.025 * RESAMPLES)],
                ordered[int(0.975 * RESAMPLES) - 1],
            ))
    return summary


def plot_bootstrap(summary) -> None:
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.3), sharey=True)
    labels = [f"{a} − {b}" for a, b in COMPARISONS]
    positions = list(range(len(COMPARISONS)))[::-1]
    for metric, (ax, title) in enumerate(zip(axes, ("CER", "WER"))):
        for pair, y in zip(COMPARISONS, positions):
            point, low, high = summary[pair][metric]
            ax.plot([low, high], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
            ax.plot(point, y, "o", color=BLUE, markersize=4.5, markeredgecolor="white")
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title(f"Δ {title} (điểm %)", fontsize=8)
        style_axis(ax)
    axes[0].set_yticks(positions, labels)
    fig.tight_layout()
    save(fig, "fig_bootstrap.pdf")
    plt.close(fig)


def edit_operations(reference: str, hypothesis: str) -> Counter:
    """Count substitutions, deletions and insertions along one optimal alignment."""
    n, m = len(reference), len(hypothesis)
    table = [[i + j if i * j == 0 else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            table[i][j] = min(
                table[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
                table[i - 1][j] + 1,
                table[i][j - 1] + 1,
            )
    counts: Counter = Counter()
    i, j = n, m
    while i or j:
        if i and j and table[i][j] == table[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            if reference[i - 1] != hypothesis[j - 1]:
                counts["S"] += 1
                counts[f"{reference[i - 1]}->{hypothesis[j - 1]}"] += 1
            i, j = i - 1, j - 1
        elif i and table[i][j] == table[i - 1][j] + 1:
            counts["D"] += 1
            counts[f"del {reference[i - 1]!r}"] += 1
            i -= 1
        else:
            counts["I"] += 1
            j -= 1
    return counts


def distance(a, b) -> int:
    """Levenshtein distance between two sequences."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j - 1] + (x != y), previous[j] + 1, current[-1] + 1))
        previous = current
    return previous[-1]


def without_punctuation(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]|_", " ", text).split())


def analyse_cvl(output: Path) -> None:
    """Analyse CVL line images, including punctuation sensitivity and writer bootstrap."""
    lines: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    csv.field_size_limit(10**7)
    path = output / "benchmark/CVL/predictions.csv.partial.gz"
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["sample_type"] == "line":
                lines[row["sample_key"]][row["variant"]] = row

    writers = unit_totals(lines, cvl_writer)
    print(f"CVL lines={len(lines)} writers={len(writers)}")
    for variant in VARIANTS:
        counts: Counter = Counter()
        for by_variant in lines.values():
            row = by_variant[variant]
            reference, prediction = row["reference_text"], row["prediction_text"]
            operations = edit_operations(reference, prediction)
            errors = operations["S"] + operations["D"] + operations["I"]
            word_errors = distance(reference.split(), prediction.split())
            assert (errors, word_errors) == (int(row["char_errors"]), int(row["word_errors"]))
            counts.update(operations)
            counts["exact"] += reference == prediction
            if variant in ("M4-global", "M4-local"):
                backbone_errors = int(by_variant["M3"]["char_errors"])
                counts["fewer_errors"] += errors < backbone_errors
                counts["more_errors"] += errors > backbone_errors
                counts["same_errors"] += errors == backbone_errors
            counts["ce"] += errors
            counts["rc"] += len(reference)
            counts["we"] += word_errors
            counts["rw"] += len(reference.split())
            bare_reference, bare_prediction = map(without_punctuation, (reference, prediction))
            counts["bce"] += distance(bare_reference, bare_prediction)
            counts["brc"] += len(bare_reference)
            counts["bwe"] += distance(bare_reference.split(), bare_prediction.split())
            counts["brw"] += len(bare_reference.split())
            counts["reference_punctuated"] += bool(re.search(r"[^\w\s]", reference))
            counts["prediction_punctuated"] += bool(re.search(r"[^\w\s]", prediction))
        print(
            f"CVL {variant}: line CER={100 * counts['ce'] / counts['rc']:.2f} "
            f"WER={100 * counts['we'] / counts['rw']:.2f} | without punctuation "
            f"CER={100 * counts['bce'] / counts['brc']:.2f} WER={100 * counts['bwe'] / counts['brw']:.2f} | "
            f"lines with punctuation: reference={100 * counts['reference_punctuated'] / len(lines):.1f}% "
            f"prediction={100 * counts['prediction_punctuated'] / len(lines):.1f}%"
        )
        print(
            f"CVL {variant}: S={counts['S']} D={counts['D']} I={counts['I']} "
            f"total={counts['ce']} exact={counts['exact']}"
        )
        substitutions = [(pair, count) for pair, count in counts.most_common() if "->" in pair]
        print(f"CVL {variant}: top substitutions={substitutions[:5]}")
        if variant in ("M4-global", "M4-local"):
            print(
                f"CVL {variant} vs M3: fewer={counts['fewer_errors']} "
                f"more={counts['more_errors']} same={counts['same_errors']}"
            )
    for (a, b), (cer, wer) in paired_bootstrap(writers).items():
        print(f"CVL {a} - {b}: CER {cer[0]:+.3f} [{cer[1]:+.3f}, {cer[2]:+.3f}] "
              f"WER {wer[0]:+.3f} [{wer[1]:+.3f}, {wer[2]:+.3f}]")


def report_training_history(output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 7.5, "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
    })
    FIGURES.mkdir(exist_ok=True)

    series = histories(output)
    plot_learning_curves(series)
    for name, points in series.items():
        best_epoch, best = min(points, key=lambda p: p[1])
        print(f"{name}: epochs={len(points)} best={best:.3f}% @ {best_epoch}")
    for name, spans in (
        ("M3", [(183, 282)]),
        ("M4-global", [(1, 59), (60, 119), (120, 400)]),
        ("M4-local", [(1, 19), (20, 400)]),
    ):
        for first, last in spans:
            values = [v for e, v in series[name] if first <= e <= last]
            print(
                f"{name} epochs {first}-{last}: n={len(values)} min={min(values):.3f} "
                f"median={statistics.median(values):.3f} max={max(values):.3f} "
                f"above10={sum(v > 10 for v in values)}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="output/ directory of train-ocr/sen")
    parser.add_argument("--iam-forms", type=Path, help="IAM forms.txt for writer-level bootstrap")
    parser.add_argument("--stats-only", action="store_true", help="print results from predictions without generating figures")
    parser.add_argument("--preview", type=Path, help="also write PNG copies of the figures here")
    arguments = parser.parse_args()
    output = arguments.output
    global PREVIEW
    PREVIEW = arguments.preview

    if not arguments.stats_only:
        report_training_history(output)

    lines = read_predictions(output)
    forms = unit_totals(lines, iam_form)
    print(f"test lines={len(lines)} forms={len(forms)}")
    summary = paired_bootstrap(forms)
    if not arguments.stats_only:
        plot_bootstrap(summary)
    for (a, b), (cer, wer) in summary.items():
        print(f"IAM form {a} - {b}: CER {cer[0]:+.3f} [{cer[1]:+.3f}, {cer[2]:+.3f}] "
              f"WER {wer[0]:+.3f} [{wer[1]:+.3f}, {wer[2]:+.3f}]")

    if arguments.iam_forms is not None:
        writer_by_form = read_iam_writers(arguments.iam_forms)
        missing = sorted(set(forms).difference(writer_by_form))
        if missing:
            parser.error(f"--iam-forms is missing {len(missing)} test forms, including {', '.join(missing[:5])}")
        writers = unit_totals(lines, lambda line_id: writer_by_form[iam_form(line_id)])
        print(f"IAM writers={len(writers)}")
        for (a, b), (cer, wer) in paired_bootstrap(writers).items():
            print(f"IAM writer {a} - {b}: CER {cer[0]:+.3f} [{cer[1]:+.3f}, {cer[2]:+.3f}] "
                  f"WER {wer[0]:+.3f} [{wer[1]:+.3f}, {wer[2]:+.3f}]")

    for variant in VARIANTS:
        counts: Counter = Counter()
        exact = 0
        for by_variant in lines.values():
            row = by_variant[variant]
            counts += edit_operations(row["reference_text"], row["prediction_text"])
            exact += row["reference_text"] == row["prediction_text"]
        rates = [100 * f[variant][0] / f[variant][1] for f in forms.values()]
        ce, rc, we, rw = (sum(form[variant][index] for form in forms.values()) for index in range(4))
        print(f"IAM {variant}: test CER={100 * ce / rc:.2f}% WER={100 * we / rw:.2f}%")
        print(f"{variant}: S={counts['S']} D={counts['D']} I={counts['I']} "
              f"exact={exact} ({100 * exact / len(lines):.1f}%) "
              f"median_form_CER={statistics.median(rates):.2f}")
        if variant == "M4-local":
            print("top confusions:", [(k, n) for k, n in counts.most_common() if "->" in k][:8])

    analyse_cvl(output)


if __name__ == "__main__":
    main()
