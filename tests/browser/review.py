"""Run with PYTHONPATH=src python tests/browser/review.py and Playwright + Chromium."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright
from llm_eval_toolkit.human import prepare, summarize

with TemporaryDirectory() as tmp, sync_playwright() as pw:
    root = Path(tmp)
    study = root / "study"
    files = prepare(Path("examples/study.json"), study)
    browser = pw.chromium.launch(executable_path=os.getenv("LLM_EVAL_CHROMIUM_PATH"))
    page = browser.new_page()
    page.set_default_timeout(3000)
    html = Path("reviewer.html").read_text(encoding="utf-8")
    page.set_content(html)
    page.click("#demo")
    assert page.is_disabled("#finish")
    page.set_input_files("#file", study / "private.json")
    page.wait_for_selector("#notice:not(:empty)")
    for name, reviewer in files.items():
        page.set_input_files("#file", study / name)
        page.wait_for_function("r=>document.querySelector('#who').textContent===r", arg=reviewer)
        page.fill("#comment", "Draft ✓")
        with page.expect_download() as event:
            page.click("#draft")
        event.value.save_as(root / "draft.json")
        page.goto("about:blank")
        page.set_content(html)
        page.set_input_files("#file", root / "draft.json")
        page.wait_for_selector("#comment")
        assert page.input_value("#comment") == "Draft ✓"
        while True:
            for select in page.locator("select").all():
                select.select_option("2")
            page.check('[value=tie]')
            if page.is_disabled("#next"):
                break
            page.click("#next")
        with page.expect_download() as event:
            page.click("#finish")
        event.value.save_as(root / name)
    report = summarize(study / "private.json", [root / name for name in files])
    assert report["votes"]["tie"] == 6
    browser.close()
    print("Browser round trip passed")
