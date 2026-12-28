"""Run with PYTHONPATH=src python tests/browser/dashboard.py."""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright
from llm_eval_toolkit.reliability import krippendorff_alpha
from llm_eval_toolkit.statistical import bootstrap_mean_ci

with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.getenv("LLM_EVAL_CHROMIUM_PATH"))
    page = browser.new_page()
    page.set_default_timeout(4000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_content(Path("dashboard.html").read_text(encoding="utf-8"))
    assert page.locator("#scores tr").count() == 4, errors
    matrix = page.evaluate("data.items.map(g=>g.map(r=>r.preference))")
    alpha = krippendorff_alpha(matrix)["estimate"]
    assert abs(page.evaluate("data.alpha") - alpha) < 1e-10
    ci = bootstrap_mean_ci([-1, 0, 1], resamples=5000)["confidence_interval"]
    assert page.evaluate("bootstrap([-1,0,1],.95)") == ci
    page.select_option("#level", "99%")
    assert "99%" in page.inner_text("#head")
    page.select_option("#filter", "Split votes")
    assert page.locator("#items tr").count() == sum(len(set(row)) > 1 for row in matrix)
    rows = [dict(item="<img>", reviewer=str(i), preference="tie",
                 scores={"A": {"Accuracy": 1}, "B": {"Accuracy": 3}}) for i in range(2)]
    page.set_input_files("#file", dict(name="report.json", mimeType="application/json",
                                       buffer=json.dumps(dict(reviews=rows)).encode()))
    page.wait_for_selector("#source.real")
    assert "Undefined" in page.inner_text("#metrics")
    assert "Unavailable" in page.inner_text("#scores")
    assert not page.locator("img").count()
    page.click("#flip")
    assert "-2.00" in page.inner_text("#scores")
    page.set_viewport_size({"width": 375, "height": 812})
    assert page.evaluate("document.body.scrollWidth <= innerWidth")
    assert not errors, errors
    import subprocess, sys, tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "benchmark.json"
        subprocess.run([sys.executable, "-m", "llm_eval_toolkit.cli", "benchmark", "--models",
                        "demo:echo", "demo:last", "--dataset", "examples/questions.jsonl",
                        "--output", str(out)], check=True, stdout=subprocess.PIPE)
        page.set_input_files("#file", out)
        page.wait_for_selector("#bench article")
        assert "demo:echo" in page.inner_text("#bench")
        prompts = Path("examples/questions.jsonl").read_text().splitlines()
        assert page.locator("#bench tbody").last.locator("tr").count() == 2 * len(prompts)
        page.click("#sample")
        assert page.is_visible("#human") and not errors
        graded = Path(tmp) / "graded.json"
        subprocess.run([sys.executable, "-m", "llm_eval_toolkit.cli", "benchmark", "--models",
                        "demo:echo", "--dataset", "benchmarks/core-100-v1.jsonl",
                        "--output", str(graded)], check=True, stdout=subprocess.PIPE)
        page.set_input_files("#file", graded)
        page.wait_for_selector("#bench article")
        assert "Answer accuracy" in page.inner_text("#bench")
        assert page.locator("#bench tbody").nth(1).locator("tr").count() == 6
        assert page.locator("#bench tbody").last.locator("tr").count() == 100
        assert not errors
        robust = Path(tmp) / "robustness.json"
        subprocess.run([sys.executable, "-m", "llm_eval_toolkit.cli", "robustness", "--models",
                        "demo:echo", "--dataset", "examples/robustness.jsonl", "--repeats", "2",
                        "--output", str(robust)], check=True, stdout=subprocess.PIPE)
        page.set_input_files("#file", robust)
        page.wait_for_selector("#bench select[aria-label='Prompt ID']")
        assert "Repeatability" in page.inner_text("#bench")
        page.get_by_label("Prompt ID", exact=True).select_option("fac-01")
        assert page.locator("#bench tbody").last.locator("tr:visible").count() == 4
        assert not errors
        rag = Path(tmp) / "rag.json"
        with rag.open("wb") as out:
            subprocess.run([sys.executable, "-m", "llm_eval_toolkit.cli", "rag-evaluate",
                            "examples/rag-traces.jsonl", "--k", "1", "3"], check=True, stdout=out)
        page.set_input_files("#file", rag)
        page.wait_for_selector("#bench select[aria-label='RAG query ID']")
        assert "Retrieval quality" in page.inner_text("#bench")
        page.get_by_label("RAG query ID", exact=True).select_option("policy-02")
        assert "invalid_context_id" in page.inner_text("#bench")
        assert not errors, errors
    browser.close()
    print("Dashboard checks passed")
