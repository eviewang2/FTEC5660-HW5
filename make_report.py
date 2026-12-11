#!/usr/bin/env python3
"""Numbers and a chart for the README report (Task 2).

Run after `python3 hw5.py --desk public_desk`:
    python3 make_report.py
It reads history.csv and results.csv, writes check_scores.png and prints
the test score, the accuracy per kind of question and the wrong answers.
"""

import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hw5 import question_kind  # noqa: E402

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b"


def main() -> None:
    history = list(csv.DictReader(open("history.csv", encoding="utf-8")))
    results = list(csv.DictReader(open("results.csv", encoding="utf-8")))
    test_acc = 100 * sum(int(r["correct"]) for r in results) / len(results)

    # ---- chart: check score per round --------------------------------
    rounds, cand, best_line, kept = [], [], [], []
    best = None
    for h in history:
        rnd, score = int(h["round"]), float(h["check_score"])
        is_kept = h["kept"] == "True"
        if best is None or is_kept:
            best = score
        rounds.append(rnd)
        cand.append(score)
        best_line.append(best)
        kept.append(is_kept)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.step(rounds, best_line, where="post", color=BLUE, lw=2,
            label="best instructions so far (check)")
    ax.scatter([r for r, k in zip(rounds, kept) if k],
               [s for s, k in zip(cand, kept) if k], s=60, color=BLUE,
               zorder=3, edgecolor="white", linewidth=2, label="candidate kept")
    ax.scatter([r for r, k in zip(rounds, kept) if not k],
               [s for s, k in zip(cand, kept) if not k], s=60, color=ORANGE,
               marker="X", zorder=3, edgecolor="white", linewidth=1,
               label="candidate rejected")
    for r, s in zip(rounds, cand):
        ax.annotate(f"{s:.0f}", (r, s), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8, color=INK)
    ax.axhline(test_acc, color=MUTED, lw=1, ls="--")
    ax.annotate(f"final test score {test_acc:.1f}%", (rounds[0], test_acc),
                textcoords="offset points", xytext=(-4, 4), ha="left",
                fontsize=8, color=MUTED)
    ax.set_xlabel("round (0 = initial instructions)")
    ax.set_ylabel("accuracy on check.json (%)")
    ax.set_xticks(rounds)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Check score per round", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig("check_scores.png")
    print("Wrote check_scores.png")

    # ---- text summary ------------------------------------------------
    print(f"\nTest score: {test_acc:.1f}%")
    print("\nRound | learn | check | candidates | kept")
    for h in history:
        print(f"{h['round']:>5} | {h.get('learn_score', ''):>5} | "
              f"{float(h['check_score']):5.1f} | {h.get('candidate_scores', ''):>10} | {h['kept']}")
    per_kind = defaultdict(list)
    for r in results:
        per_kind[question_kind(r["question"])].append(int(r["correct"]))
    print("\nTest accuracy per kind of question:")
    for kind, v in sorted(per_kind.items()):
        print(f"  {kind:12s} {sum(v)}/{len(v)}")
    print("\nWrong answers on test.json:")
    for r in results:
        if r["correct"] == "0":
            print(f"  {r['id']}  {r['question']}\n        ours {r['model_answer']}"
                  f"  desk {r['correct_answer']}")


if __name__ == "__main__":
    main()
