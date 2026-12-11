# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

> Run: `python3 hw5.py --desk public_desk`, then `python3 make_report.py`
> (writes `check_scores.png` and prints the numbers used below).

### 1. The loop

```mermaid
flowchart TD
    A[best = INITIAL_INSTRUCTIONS<br/>score on check] --> B[score best on learn.json<br/>reused if best did not change]
    B --> C[pick up to 16 mistakes<br/>round-robin over the 6 kinds of question]
    C --> D[diagnosis: llm proposes up to 5 formulas per mistake<br/>calc keeps only formulas that give the desk's number = VERIFIED]
    D --> E[optimizer llm_creative, 2 samples in parallel<br/>accuracy per kind + correct examples + mistakes<br/>+ analyst formula + VERIFIED formulas + rejected rewrites]
    E --> F[drop any rounding rule]
    F --> G[score each candidate on check.json]
    G --> H{best candidate >= best + 2 points?}
    H -- yes --> I[keep it: new best] --> J
    H -- no --> K[reject; show it to the optimizer next round] --> J
    J{5 rounds done, check >= 99%,<br/>or calls/time budget low?}
    J -- no --> B
    J -- yes --> L[return best instructions]
```

**Description.** The analyst answers with *program-aided* answers: it writes one
arithmetic formula in JSON and the provided `calc()` computes it exactly (any
`round()` in the formula is removed), so long calculations cannot slip; if the
formula cannot be computed the model's own number is used; if no number can
be read at all, it asks once more (at most 2 calls per question). Each round, the loop scores the current best instructions on
`learn.json` and picks up to 16 wrong answers, **round-robin over the six kinds
of question** (at most 4 per kind) so the optimizer sees every kind of error,
not ten of the same. Because the desk's number is the only feedback, a
**diagnosis step** asks `llm` to propose up to five formulas per mistake that
could reproduce the desk's number (percentage vs amount, total vs per-year /
compound, percentage points vs relative change, base year, units, sign, ...),
and `calc()` keeps only the ones that really match: these are *verified
hypotheses*, so the optimizer does not have to trust its own arithmetic. The
**optimizer prompt** (`OPTIMIZER_SYSTEM`) gives `llm_creative` the current
instructions, the accuracy per kind on learn, one already-correct example per
kind ("keep these right"), the mistakes with the analyst's formula and the
verified formulas, and the last rejected rewrites with their scores; it must
write one general rule per kind (formula with V_start, V_end, n; unit; sign),
follow the majority of the verified formulas, use no company names or numbers,
and never round. Lines that tell the analyst to round are filtered out. Two
candidates are sampled per round (one in the last round if the budget is low)
and each is scored on `check.json`. **Keep rule:** the best candidate replaces
the current instructions only if it is at least **2 points** (2 questions)
better on check, so a one-question gain from luck is not kept. **Stopping:**
after 5 rounds, when check accuracy reaches 99%, or before a round that would
not fit in the call budget (1,500 calls minus a margin of 30) or the time budget
(20 minutes for `improve()`, measured from the speed of earlier scorings). A
typical run uses about 1,000–1,450 calls. Every round is inside `try/except`,
so a failed call can never lose the best instructions found so far.

### 2. Check score per round and test score

![check score per round](check_scores.png)

| Round | learn | check (best candidate) | all candidates | kept |
| --- | --- | --- | --- | --- |
| 0 | – | _fill from make_report.py_ | – | yes |
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |
| 5 | | | | |

**Score on `test.json`: _xx_/100 (_xx_%).**

### 3. The learned instructions

```text
(paste best_instructions.txt here)
```

What the loop found about the Harbour desk's house style (compare each rule
with the evidence in `results.csv`):

| Kind | Rule in best_instructions.txt | Correct? |
| --- | --- | --- |
| change | _e.g. percentage change (V_end − V_start)/V_start × 100_ | |
| growth | _e.g. compound annual rate ((V_end/V_start)^(1/n) − 1) × 100_ | |
| share | _e.g. difference of the two shares in percentage points_ | |
| by how much | _e.g. amount V_end − V_start in table units_ | |
| average | _e.g. mean of the two years_ | |
| ratio | _e.g. A / B as a plain number_ | |

Slightly wrong rules: _(check: is any formula's base year, sign, ×100, n, or a
rounding instruction slightly off? e.g. n counted as the number of years instead
of the number of intervals)_

### 4. A mistake the analyst still makes

_(pick one row with `correct = 0` from `results.csv` / make_report.py: the
question, our answer, the desk's answer, and why: wrong row or column read,
a rule that does not cover this case, sign, units, ...)_

## Task 3: Reflection — my guidelines for human-AI collaboration

Building this homework's loop taught me something simple: the agent became
good not because the model was clever, but because the loop around it was
honest. It was shown its real mistakes, every new idea was tested on
questions it had not learned from, and a change was kept only if it really
helped. I think good human-AI collaboration needs the same three things.

**1. Humans own the goal and the judgment; AI owns the search.** The desk's
house style was a human decision; the loop only discovered it. In my own work,
I decide what "correct" means — the question, the metric, the ethical limits —
and let AI explore the many possible answers quickly. When I cannot say what a
good result looks like, the AI cannot help me find it.

**2. Verify, don't trust.** The optimizer often wrote rules that sounded
right but were slightly wrong (rounding too early, the wrong base year). The
fix was not a better prompt but a check: `calc()` for arithmetic and a
held-out set for every rewrite. I want to treat AI output like a strong but
unchecked draft from a colleague — useful, and always checked against data,
sources, or a test before I rely on it.

**3. Keep feedback loops small and visible.** The loop worked because each
round left a record (`history.csv`): what changed, what it scored, whether it
was kept. When I collaborate with AI, I keep the same habit — small steps, a
record of what was tried and why, so I can understand and undo decisions
instead of accepting one big opaque answer.

**4. Use AI to grow, not to replace, my own skill.** The risk of relying on AI
is that I stop practising the thinking it does for me. My rule: for things I
am trying to learn, I try first and use AI as a tutor or reviewer; for things I
already master, I let AI do the routine part so I can spend time on harder
problems. I should be able to explain every result I submit.

**5. Expand agency, never hide it.** AI should increase what people can do and
decide, not decide for them silently. That means being clear when AI was used,
keeping a human in the loop for decisions that affect people (money, health,
jobs), and designing systems whose rules can be read — like the plain-text
instructions this loop produces, which a human analyst can inspect and correct.

**6. Building agents makes me a better learner.** Writing the optimizer
prompt forced me to describe what makes a mistake useful: diverse examples,
the right answer, a hypothesis that can be checked. That is also how I should
learn from my own mistakes — collect them, find the pattern, test the fix, and
keep it only if it really works.
