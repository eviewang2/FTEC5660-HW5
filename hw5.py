#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. Plain and neutral on purpose: the loop has
# to learn the house style, so nothing about any desk's style is written here.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. You answer questions "
    "about a company's annual report. Use the table and the text."
)

# The reply format of the provided starter (kept for reference).
ANSWER_FORMAT = """
Reply with JSON only: {"answer": <a number>}
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round to fewer than 4 decimals."""

# Our reply format: program-aided answers (PAL). The analyst writes ONE
# formula and calc() computes it exactly, so long arithmetic cannot slip.
# These are general reading rules, not any desk's house style.
PAL_FORMAT = """
How to answer:
1. Decide which rule in the instructions above applies to this question.
2. Find the exact numbers in the table. Match each year to its column header
   carefully (columns may run from newest to oldest). A number in
   parentheses, e.g. (1,244), is negative.
3. Write ONE arithmetic formula with only numbers and + - * / ** ( ) that
   computes the answer. Never use round(): the answer must not be rounded.
Reply with JSON only: {"formula": "<the formula>", "answer": <its value>}
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%)."""

# ---- settings of the loop -------------------------------------------------
N_CANDIDATES = 2        # new instructions sampled per round (if budget allows)
KEEP_MARGIN = 2.0       # keep a candidate only if it beats best by >= 2 points
MAX_SHOW = 16           # mistakes shown to the optimizer per round
PER_KIND = 4            # at most this many mistakes of one kind
DIAG_CHUNK = 6          # mistakes per diagnosis call
SAFETY_CALLS = 30       # never plan to use the last calls of the budget
TIME_BUDGET = 20 * 60   # seconds for improve(); the run limit is 30 minutes

# What answer() saw last for each question id: the formula it wrote. The
# optimizer is shown the analyst's formula next to the desk's number.
_TRACE: dict[str, str] = {}
_TRACE_LOCK = threading.Lock()


def _normalize_formula(formula: str) -> str:
    """Clean a formula for calc(): no $ or thousands commas, no round()."""
    text = str(formula or "").strip().strip("=").strip()
    text = (text.replace("$", "").replace("×", "*").replace("÷", "/")
            .replace("−", "-").replace("^", "**"))
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 1,452.4 -> 1452.4
    # round(x, n) -> (x): the desk grades to 0.5%, so we never round.
    for _ in range(20):
        match = re.search(r"\bround\s*\(", text)
        if not match:
            break
        i = j = match.end()
        depth, comma = 1, None
        while j < len(text) and depth:
            ch = text[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 1 and comma is None:
                comma = j
            j += 1
        if depth:
            break
        inner = text[i:comma if comma is not None else j - 1]
        text = text[:match.start()] + "(" + inner + ")" + text[j:]
    return text


def _eval_formula(formula: str) -> float | None:
    """The value of a formula, or None."""
    if not formula:
        return None
    return calc(_normalize_formula(formula))


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer ONE question: the model writes a formula, calc() computes it.

    One model call per question. If the formula cannot be computed, we use
    the number the model gave.
    """
    reply = ask(llm, instructions + "\n" + PAL_FORMAT,
                item["report"] + "\n\nQUESTION: " + item["question"])
    data = parse_json(reply)
    formula = str(data.get("formula") or "")
    value = _eval_formula(formula)
    if value is None:
        value = to_float(data.get("answer"))
    with _TRACE_LOCK:
        _TRACE[item["id"]] = formula
    return value


# ---- helpers of the loop --------------------------------------------------

# The six kinds of question share the same wording on every desk (handout,
# Section 3.1). Grouping by kind is not a house style: it only lets us show
# the optimizer a mix of mistakes and report accuracy per kind.
_KINDS = [("share", r"as a share of"), ("by how much", r"^\s*by how much"),
          ("average", r"\baverage\b"), ("ratio", r"\bratio\b"),
          ("growth", r"\bgrowth\b"), ("change", r"\bchange\b")]


def question_kind(question: str) -> str:
    q = question.lower()
    for kind, pattern in _KINDS:
        if re.search(pattern, q):
            return kind
    return "other"


def _short_report(report: str, table_chars: int = 2500,
                  text_chars: int = 400) -> str:
    """The table, and only the start of the notes (they can be very long)."""
    if "\nTEXT\n" in report:
        table, text = report.split("\nTEXT\n", 1)
    else:
        table, text = report, ""
    out = table.strip()[:table_chars]
    if text.strip():
        out += "\nTEXT (start)\n" + text.strip()[:text_chars]
    return out


def _pick_mistakes(wrong: list[dict], rng: random.Random,
                   limit: int = MAX_SHOW) -> list[dict]:
    """A mix of mistakes: round-robin over the kinds of question."""
    groups: dict[str, list[dict]] = {}
    for row in wrong:
        groups.setdefault(question_kind(row["question"]), []).append(row)
    for rows in groups.values():
        rng.shuffle(rows)
    # Kinds with the most mistakes first.
    order = sorted(groups, key=lambda k: -len(groups[k]))
    picked: list[dict] = []
    for depth in range(PER_KIND):
        for kind in order:
            if len(picked) < limit and depth < len(groups[kind]):
                picked.append(groups[kind][depth])
    return picked


DIAGNOSE_SYSTEM = """You are a forensic financial analyst. A research desk answers questions about
annual-report tables in its own unwritten house style. For each case you get
the table, the question and the desk's correct number. Find arithmetic
formulas, using numbers from the table, that reproduce the desk's number.

Consider several readings, for example: the absolute difference; the
percentage change relative to the earlier or to the later value; the total
change or the change per year (simple average per year, or the compound
annual rate with ** (1/n)); for shares, the difference in percentage points
or the relative change of the share; fractions or percentages (x100); either
order of a ratio; the table's units or rescaled units (x1000, /1000); the
opposite sign; an average over the two years named or over every year in
between; another row or column with a similar name.

Write each formula with numbers only and + - * / ** ( ) (no round, no names).
Give up to 5 formulas per case, the most likely first.
Reply with JSON only:
{"cases": [{"id": "<case id>", "formulas": ["<formula>", "..."]}]}"""


def _diagnose(llm: Any, rows: list[dict]) -> dict[str, list[str]]:
    """For each wrong row, formulas that reproduce the desk's number.

    The model proposes formulas; calc() checks them, so only formulas that
    really give the desk's number are kept (they are 'verified').
    """
    if not rows:
        return {}
    chunks = [rows[i:i + DIAG_CHUNK] for i in range(0, len(rows), DIAG_CHUNK)]

    def one(chunk: list[dict]) -> str:
        user = "\n\n".join(
            f"=== CASE {r['id']}\n{_short_report(r['report'])}\n\n"
            f"QUESTION: {r['question']}\nDESK'S CORRECT ANSWER: {r['correct_answer']}"
            for r in chunk)
        return ask(llm, DIAGNOSE_SYSTEM, user)

    with ThreadPoolExecutor(min(4, len(chunks))) as pool:
        replies = list(pool.map(one, chunks))
    by_id = {r["id"]: r for r in rows}
    found: dict[str, list[str]] = {r["id"]: [] for r in rows}
    for reply in replies:
        cases = parse_json(reply).get("cases")
        if not isinstance(cases, list):
            continue
        for case in cases:
            if not isinstance(case, dict) or case.get("id") not in by_id:
                continue
            row = by_id[case["id"]]
            formulas = case.get("formulas") or []
            if not isinstance(formulas, list):
                continue
            for f in formulas[:6]:
                f = _normalize_formula(str(f))
                if (is_correct(calc(f), row["correct_answer"])
                        and f not in found[row["id"]]):
                    found[row["id"]].append(f)
    return {k: v[:3] for k, v in found.items()}


OPTIMIZER_SYSTEM = """You improve the instructions of an LLM analyst at an equity-research desk.
The desk answers every kind of question in its own fixed, unwritten house
style (which formula, which base, total or per year, percentage or amount,
which sign). The analyst must learn this style from the desk's past answers.

You get the current instructions, the analyst's accuracy per kind of
question, some questions it already gets right, and its mistakes. For many
mistakes we found formulas that reproduce the desk's number exactly
(VERIFIED with a calculator): trust them more than your own arithmetic.

Write a new, complete set of instructions:
- One short section per kind of question (change, growth, share, by how much,
  average, ratio, and other). For each, give the exact general formula in
  words and symbols (e.g. with V_start, V_end and n = number of years between
  them), whether the result is an amount in the units of the table or a
  percentage written as a number, and its sign.
- Infer each rule from the pattern shared by the VERIFIED formulas of that
  kind across different companies. If they disagree, follow the majority and
  keep the rule simple. If a kind has no verified formula, keep its rule.
- Keep the rule for a kind that is already mostly right unless the evidence
  clearly contradicts it.
- Rules must be general: no company names, row names or numbers from these
  tables.
- Never tell the analyst to round: answers are graded to 0.5%.
- Add short general reminders about reading the table (year columns,
  negatives in parentheses, units) only if the mistakes show that problem.
- At most 450 words.
Reply with the new instructions only, between <instructions> and </instructions>."""


def _optimizer_prompt(best: str, learn_rows: list[dict],
                      formulas: dict[str, str], shown: list[dict],
                      verified: dict[str, list[str]],
                      rejected: list[tuple[float, str]], best_check: float,
                      rng: random.Random) -> str:
    """The evidence for the optimizer, grouped by kind of question."""
    per_kind: dict[str, list[int]] = {}
    for r in learn_rows:
        per_kind.setdefault(question_kind(r["question"]), []).append(r["correct"])
    total = sum(r["correct"] for r in learn_rows)
    parts = [f"CURRENT INSTRUCTIONS:\n{best}",
             f"ACCURACY ON LAST QUARTER'S QUESTIONS: {total}/{len(learn_rows)}\n"
             + "\n".join(f"- {k}: {sum(v)}/{len(v)} correct"
                         for k, v in sorted(per_kind.items()))]

    right = [r for r in learn_rows if r["correct"] and formulas.get(r["id"])]
    rng.shuffle(right)
    seen: set[str] = set()
    examples = []
    for r in right:
        kind = question_kind(r["question"])
        if kind not in seen:
            seen.add(kind)
            examples.append(f"[{kind}] {r['question']}\n  analyst formula: "
                            f"{formulas[r['id']]}  -> desk answer {r['correct_answer']}")
    if examples:
        parts.append("ALREADY CORRECT (keep these right):\n" + "\n".join(examples))

    if rejected:
        parts.append("EARLIER REWRITES THAT WERE REJECTED (they scored worse "
                     f"than the current {best_check:.1f}% on held-out questions; "
                     "do not repeat what made them worse):\n" + "\n\n".join(
                         f"[scored {acc:.1f}%]\n{text[:1500]}"
                         for acc, text in rejected[-2:]))

    blocks: dict[str, list[str]] = {}
    for r in shown:
        kind = question_kind(r["question"])
        ver = verified.get(r["id"]) or []
        blocks.setdefault(kind, []).append(
            f"--- {r['id']}\n{_short_report(r['report'], 1800, 250)}\n\n"
            f"QUESTION: {r['question']}\n"
            f"ANALYST FORMULA: {formulas.get(r['id']) or '(none)'}\n"
            f"ANALYST ANSWER: {r['model_answer']}\n"
            f"DESK'S CORRECT ANSWER: {r['correct_answer']}\n"
            + ("VERIFIED formulas giving the desk's answer: " + " | ".join(ver)
               if ver else "VERIFIED formulas: none found"))
    parts.append("MISTAKES, grouped by kind of question:\n" + "\n\n".join(
        f"##### {kind}\n" + "\n\n".join(items) for kind, items in blocks.items()))
    parts.append("Now write the improved instructions.")
    return "\n\n".join(parts)


_ROUNDING_RULE = re.compile(
    r"\bround(?:ed|ing)?\b.*\b(?:decimal|places?|nearest|digits?|integer|whole)\b",
    re.I)


def _clean_instructions(reply: str) -> str:
    """The text between <instructions> tags, without rounding rules."""
    match = re.search(r"<instructions>(.*?)(?:</instructions>|$)", reply or "",
                      re.S | re.I)
    text = (match.group(1) if match else (reply or "")).strip()
    lines = []
    for line in text.splitlines():
        low = line.lower()
        if _ROUNDING_RULE.search(line) and not re.search(
                r"\b(not|never|don't|do not|avoid|no)\b", low):
            continue  # a rule like "round all answers to one decimal"
        lines.append(line)
    text = "\n".join(lines).strip()
    return text if len(text) >= 40 else ""


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Self-improving loop: diagnose mistakes, rewrite, keep if better.

    Each round:
      1. score the best instructions on learn (reused if nothing changed);
      2. pick a mix of mistakes (round-robin over kinds of question);
      3. diagnosis: llm proposes formulas that could give the desk's number,
         calc() keeps only those that really do (verified hypotheses);
      4. optimizer (llm_creative) reads accuracy per kind, correct examples,
         mistakes with the analyst's formula and the verified formulas, and
         rejected rewrites, and writes up to N_CANDIDATES new instructions;
      5. each candidate is scored on check; the best candidate is kept only
         if it beats the current best by KEEP_MARGIN points.
    Stops after max_rounds, when check is ~perfect, or before the call or
    time budget runs out.
    """
    start = time.time()
    limit = int(getattr(llm, "limit", MAX_CALLS) or MAX_CALLS)
    rng = random.Random(5660)
    history: list[dict] = []
    best = INITIAL_INSTRUCTIONS
    secs_per_item = [1.0]  # measured time of one score() per question

    def calls_left() -> int:
        return limit - llm.calls() - SAFETY_CALLS

    def fits(n_items: int) -> bool:
        """Is there time and budget for answering n_items more questions?"""
        need_secs = n_items * secs_per_item[-1] * 1.3
        return (calls_left() >= n_items
                and time.time() - start + need_secs < TIME_BUDGET)

    def timed_score(instructions: str, items: list[dict]):
        t = time.time()
        result = score(llm, instructions, items)
        secs_per_item.append(max((time.time() - t) / max(len(items), 1), 0.05))
        return result

    try:
        best_check, _ = timed_score(best, check)
    except Exception as exc:  # never crash: return what we have
        print(f"  (initial scoring failed: {str(exc)[:80]})")
        return best, history
    history.append({"round": 0, "learn_score": "", "check_score": best_check,
                    "best_check": best_check, "candidate_scores": "",
                    "kept": True, "calls": llm.calls(), "instructions": best})
    print(f"Round 0: check {best_check:.1f}% (initial instructions)")

    learn_rows: list[dict] | None = None
    learn_acc = 0.0
    formulas: dict[str, str] = {}
    verified: dict[str, list[str]] = {}
    rejected: list[tuple[float, str]] = []

    for rnd in range(1, max_rounds + 1):
        try:
            if best_check >= 99.0:
                print("Check score is ~perfect: stop.")
                break
            if not fits((len(learn) if learn_rows is None else 0) + len(check) + 8):
                print("Not enough calls or time for another round: stop.")
                break

            # 1. mistakes of the best instructions on learn
            if learn_rows is None:
                learn_acc, learn_rows = timed_score(best, learn)
                with _TRACE_LOCK:
                    formulas = {r["id"]: _TRACE.get(r["id"], "") for r in learn_rows}
                verified = {}
            wrong = [r for r in learn_rows if not r["correct"]]
            if not wrong:
                print("No mistakes left on learn: stop.")
                break

            # 2-3. a mix of mistakes, diagnosed and verified with calc()
            shown = _pick_mistakes(wrong, rng)
            verified.update(_diagnose(llm, [r for r in shown if r["id"] not in verified]))

            # 4. optimizer: new candidate instructions
            prompt = _optimizer_prompt(best, learn_rows, formulas, shown,
                                       verified, rejected, best_check, rng)
            n_cand = max(1, min(N_CANDIDATES, calls_left() // (len(check) + 2)))
            candidates: list[str] = []
            for _ in range(2):  # a second try if a reply was empty or a copy
                need = n_cand - len(candidates)
                if need <= 0 or calls_left() < len(check) + need:
                    break
                with ThreadPoolExecutor(need) as pool:  # sampled in parallel
                    replies = list(pool.map(
                        lambda _: ask(llm_creative, OPTIMIZER_SYSTEM, prompt),
                        range(need)))
                for text in map(_clean_instructions, replies):
                    if text and text != best and text not in candidates:
                        candidates.append(text)

            # 5. score candidates on check, keep the best if clearly better
            scored: list[tuple[float, str]] = []
            for text in candidates:
                if not fits(len(check)):
                    break
                acc, _ = timed_score(text, check)
                scored.append((acc, text))
            if not scored:
                if not fits(len(check)):
                    print("Not enough calls or time to score a candidate: stop.")
                    break
                print(f"Round {rnd}: the optimizer gave no usable candidate.")
                continue
            new_check, new = max(scored, key=lambda t: t[0])
            kept = new_check >= best_check + KEEP_MARGIN
            history.append({
                "round": rnd, "learn_score": round(learn_acc, 2),
                "check_score": new_check, "best_check": best_check,
                "candidate_scores": "; ".join(f"{a:.1f}" for a, _ in scored),
                "kept": kept, "calls": llm.calls(), "instructions": new})
            n_ver = sum(1 for r in shown if verified.get(r["id"]))
            print(f"Round {rnd}: learn {learn_acc:.1f}%, {len(wrong)} mistakes "
                  f"({len(shown)} shown, {n_ver} verified), candidates "
                  f"{[round(a, 1) for a, _ in scored]} vs best {best_check:.1f}% -> "
                  f"{'KEEP' if kept else 'reject'}  [{llm.calls()} calls, "
                  f"{(time.time() - start) / 60:.1f} min]")
            if kept:
                best, best_check = new, new_check
                learn_rows, rejected = None, []
            else:
                rejected = (rejected + sorted(scored, key=lambda t: -t[0])[:1])[-2:]
        except Exception as exc:  # a failed round must not lose the best so far
            print(f"  (round {rnd} failed: {str(exc)[:120]})")
            continue
    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
