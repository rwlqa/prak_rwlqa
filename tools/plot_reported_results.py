"""Render article and slide figures from aggregate experiment results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = json.loads((Path(__file__).with_name("figure_data.json")).read_text())
LIMIT = SUMMARY["reported_setup"]["overall_energy_tolerance_percent"]
POLICIES = {row["policy"]: row for row in SUMMARY["policies"]}
ORDER = ("fresh_2", "fresh_5", "classifier", "loss_predictor")
TEXT = {
    "ru": {
        "x": "Средняя задержка, % от эталона",
        "y": "ES, % от эталона",
        "limit": "Допуск 105%",
        "reference": "Новая генерация, 10 шагов (эталон)",
        "article_policy": ("Новая генерация, 2 шага", "Новая генерация, 5 шагов",
                           "Классификатор действий",
                           "Выбор по прогнозу потери"),
    },
    "en": {
        "x": "Mean latency, % of reference",
        "y": "ES, % of reference",
        "limit": "105% tolerance",
        "reference": "Ten-step restart (reference)",
        "article_policy": ("Two-step restart", "Five-step restart",
                           "Action classifier",
                           "Selection by predicted loss"),
    },
}
INK, BLUE, RED, MUTED = "#20252d", "#104e86", "#a03939", "#596474"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#9aa4b0",
    "xtick.color": INK, "ytick.color": INK, "axes.spines.right": False,
    "axes.spines.top": False,
})


def number(value, language):
    result = f"{value:g}"
    return result.replace(".", ",") if language == "ru" else result


def setup(ax, language, label, ticks):
    ax.set_ylabel(label)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: number(value, language)))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5e9ee", linewidth=.7)
    return ax.axhline(LIMIT, color=RED, linestyle=(0, (4, 3)), linewidth=1.15)


def draw_article_policies(language, output):
    labels = TEXT[language]
    fig, (ax, legend_ax) = plt.subplots(
        2, 1, figsize=(6.65, 3.8), height_ratios=(3, 1), layout="constrained"
    )
    tolerance = setup(ax, language, labels["y"], range(100, 108))
    ax.set_xlabel(labels["x"])
    ax.set_xlim(30, 106)
    ax.set_ylim(99.4, 107.15)
    ax.set_xticks(range(30, 101, 10))
    styles = (
        ("v", "#8a5a3b"), ("s", "#31736e"),
        ("P", "#495360"), ("D", BLUE),
    )
    points = []
    for key, (marker, color) in zip(ORDER, styles):
        row = POLICIES[key]
        point = ax.scatter(
            row["mean_latency_percent_of_fresh10"], row["energy_percent_of_fresh10"],
            s=67 if key == "loss_predictor" else 43, marker=marker, color=color,
            edgecolors="white", linewidths=.55, zorder=4,
        )
        points.append(point)
    reference = ax.scatter(100, 100, marker="o", s=48, facecolors="white",
                           edgecolors=MUTED, linewidths=1.25, zorder=4)
    legend_ax.set_axis_off()
    handles = [points[-1], points[0], points[1], reference, points[2], tolerance]
    names = labels["article_policy"]
    legend = legend_ax.legend(
        handles, [names[3], names[0], names[1], labels["reference"], names[2], labels["limit"]],
        loc="center", ncol=2, frameon=False, handletextpad=.6, columnspacing=1.7,
        borderaxespad=0, fontsize=10,
    )
    legend.get_texts()[0].set_fontweight("bold")
    fig.savefig(output, bbox_inches="tight", pad_inches=.07)
    plt.close(fig)


def draw_slide_comparison(output):
    fig, (ax, legend_ax) = plt.subplots(
        ncols=2, figsize=(7.05, 2.67), width_ratios=(1.53, 1),
        layout="constrained",
    )
    tolerance = setup(ax, "ru", "ES, % от эталона", range(100, 109, 2))
    ax.set_xlabel("Средняя задержка, % от эталона")
    ax.set_xlim(29, 105)
    ax.set_ylim(99.2, 108.5)
    ax.set_xticks([30, 50, 70, 90, 100])
    actions = {row["action"]: row for row in SUMMARY["actions"]}
    items = (
        (POLICIES["loss_predictor"], "Прогноз потери", "D", BLUE),
        (POLICIES["classifier"], "Классификатор", "P", "#495360"),
        (actions["continue"], "Продолжение", "x", "#8a5a3b"),
        (actions["rollback_2"], "Возврат на 2 шага", "^", "#985231"),
        (actions["rollback_4"], "Возврат на 4 шага", "v", "#985231"),
        (actions["fresh_2"], "Новая генерация, 2 шага", "s", "#31736e"),
        (actions["fresh_5"], "Новая генерация, 5 шагов", "o", "#31736e"),
        (actions["fresh_10"], "Эталон, 10 шагов", "o", MUTED),
    )
    handles, labels = [], []
    for index, (row, label, marker, color) in enumerate(items):
        point = ax.scatter(
            row["mean_latency_percent_of_fresh10"], row["energy_percent_of_fresh10"],
            s=60 if index == 0 else 44, marker=marker, color=color, zorder=4,
        )
        if index == len(items) - 1:
            point.set_facecolor("white")
            point.set_edgecolor(color)
        handles.append(point)
        labels.append(label)
    legend_ax.set_axis_off()
    legend = legend_ax.legend(
        [*handles, tolerance], [*labels, "Допуск 105%"], loc="center left",
        frameon=False, labelspacing=.45, handletextpad=.5, borderaxespad=0,
        fontsize=10.5,
    )
    legend.get_texts()[0].set_fontweight("bold")
    fig.savefig(output, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def main():
    for language in TEXT:
        draw_article_policies(language, ROOT / f"paper/figures/policies-{language}.pdf")
    draw_slide_comparison(ROOT / "slides/figures/comparison-ru.pdf")


if __name__ == "__main__":
    main()
