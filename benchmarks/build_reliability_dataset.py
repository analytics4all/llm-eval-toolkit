"""Generate 60 synthetic, exact-reference reliability cases. Human review pending."""
from pathlib import Path
import json
from llm_eval_toolkit.dataset_registry import create_snapshot, save_snapshot


def records():
    rows = []
    def add(category, group, n, prompt, ref, difficulty):
        rows.append({"id": f"{category}-{group}-{n:02}", "prompt": prompt + " Reply with only the requested answer.",
                     "reference": str(ref), "category": category, "group_id": f"{category}-{group}",
                     "difficulty": difficulty, "split": "test"})
    for i in range(1, 6):
        add("arithmetic", "addition", i, f"What is {17*i+13} plus {9*i+27}?", 26*i+40, "easy")
        add("arithmetic", "multiply", i, f"What is {i+8} multiplied by {i+11}?", (i+8)*(i+11), "medium")
        add("arithmetic", "division", i, f"What is {((i+7)*(i+3))} divided by {i+3}?", i+7, "medium")
        add("reasoning", "ordering", i, f"Object A{i} is heavier than B{i}. B{i} is heavier than C{i}. Which object is lightest?", f"C{i}", "easy")
        add("reasoning", "sets", i, f"Every fictional V{i} belongs to group W{i}. T{i} is a V{i}. Does T{i} belong to W{i}? Answer yes or no.", "yes", "easy")
        add("reasoning", "negation", i, f"None of the cards labeled Z{i} is red. Card Q{i} is labeled Z{i}. Is Q{i} red? Answer yes or no.", "no", "medium")
        label = f"R{i}X{i+2}"
        add("instructions", "copy", i, f"Copy this exact case-sensitive identifier: {label}.", label, "easy")
        add("instructions", "uppercase", i, f"Convert kun{i}fa to uppercase.", f"KUN{i}FA", "easy")
        add("instructions", "reverse", i, f"Reverse the order of these three tokens, separating them by a single space: {i} green north.", f"north green {i}", "medium")
        add("context", "lookup", i, f"Fictional record: bin P{i} contains {3*i+2} blue parts and {4*i+1} red parts. How many blue parts are in P{i}?", 3*i+2, "easy")
        add("context", "compare", i, f"Fictional schedule: Lab J{i} opens at {i+6}:00 and Lab K{i} opens at {i+8}:00. Which lab opens earlier? Give the lab identifier.", f"J{i}", "medium")
        add("context", "unknown", i, f"Fictional record: Permit M{i} expires on May {i+10}. What is its renewal fee? If absent, answer UNKNOWN.", "UNKNOWN", "medium")
    return rows


if __name__ == "__main__":
    destination = Path(__file__).parent
    rows = records()
    with (destination / "reliability-60-v1.jsonl").open("x", encoding="utf-8") as out:
        out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    save_snapshot(destination / "reliability-60-v1.json",
                  create_snapshot(rows, "reliability-60", "1.0.0"))
