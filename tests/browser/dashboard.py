"""Run with PYTHONPATH=src python tests/browser/dashboard.py."""
import json
import shutil
from pathlib import Path
from playwright.sync_api import sync_playwright
from llm_eval_toolkit.reliability import krippendorff_alpha
from llm_eval_toolkit.statistical import bootstrap_mean_ci

with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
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
        paired = dict(format="paired-judge-v1", judge="local", models=["x", "y"],
                      rubric={"accuracy": ["poor", "good"]}, items={"q1": dict(status="failed")},
                      summary=dict(score_coverage=0, preference_coverage=0,
                                   counts={"failed": 1}, constant_criteria=[]))
        calibrated = dict(format="judge-calibration-v1", judge="local", fit_scored=1,
                          fit_prompts=1, test_scored=2, test_prompts=2, preference_pairs=0,
                          held_out_items=2, no_majority=1, preference=None,
                          human_agreement={"estimate": None}, audit={},
                          criteria=dict(accuracy=dict(offset=.5, raw_mae=.5, adjusted_mae=0,
                                                      mae_reduction=bootstrap_mean_ci([.5, .5]))))
        for payload, expected in [(paired, "Blind pairs"), (calibrated, "Held-out mean absolute error")]:
            page.set_input_files("#file", dict(name="judge.json", mimeType="application/json",
                                               buffer=json.dumps(payload).encode()))
            page.get_by_text(expected, exact=True).wait_for()
            assert not page.inner_text("#error")
            assert not errors
    browser.close()
    print("Dashboard checks passed")
