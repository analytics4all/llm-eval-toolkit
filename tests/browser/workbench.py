"""Real browser/API round trip; fixtures replace only outbound GitHub/model reads."""
import json
import os
from pathlib import Path
import tempfile
import threading

from playwright.sync_api import sync_playwright
from llm_eval_toolkit.workbench.repository import Snapshot
from llm_eval_toolkit.workbench.server import make_server

FILES = {
 'index.html': '<html><script>window.claude?.use("sample"); target.innerHTML = userText;</script></html>',
 'server.py': 'from mcp.server.fastmcp import FastMCP\nserver = FastMCP("example")\n',
 'skills/review/SKILL.md': '---\nname: review\ndescription: Review documents\n---\nRead, assess, and validate.\n',
 'test-cases.json': '[{"id":"first","expected":"qualified"}]',
}

def loader(repo):
 return Snapshot('example/review-app','https://github.com/example/review-app','b'*40,FILES,len(FILES))

def planner(*args):
 return json.dumps({'summary':'<img src=x onerror="window.injected=true"> Review the evidence.',
                    'recommendations':[{'id':'outcomes','reason':'Check the observed verdict.'}]}),None,None

with tempfile.TemporaryDirectory() as temporary:
 server=make_server(port=0,data_dir=temporary,loader=loader,generator=planner)
 thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
 try:
  with sync_playwright() as pw:
   browser=pw.chromium.launch(executable_path=os.getenv('LLM_EVAL_CHROMIUM_PATH'))
   page=browser.new_page(viewport={'width':1440,'height':1100})
   page.set_default_timeout(10000)
   errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
   page.goto('http://127.0.0.1:'+str(server.server_address[1]))
   page.wait_for_function('() => !document.getElementById("inspect-button").disabled')
   page.fill('#repo-url','https://github.com/example/review-app')
   page.fill('#focus','Test evidence grounding and injection resistance.')
   page.click('#inspect-button')
   page.wait_for_selector('#analysis-section:visible')
   assert page.locator('#type-pills .type-pill').count()==3
   assert 'Claude artifact runtime' in page.inner_text('#runtime-notes')
   page.click('.artifacts-panel summary')
   rows=[{'id':'capture-01','candidate':{'verdict':'qualified','score':91},'expected':{'verdict':'qualified'}}]
   page.set_input_files('#records-file',{'name':'outputs.jsonl','mimeType':'application/json',
        'buffer':json.dumps(rows).encode()})
   page.set_input_files('#schema-file',{'name':'schema.json','mimeType':'application/json',
        'buffer':json.dumps({'type':'object','required':['verdict'],
                            'properties':{'verdict':{'type':'string'}}}).encode()})
   page.wait_for_function('() => document.getElementById("records-label").textContent.includes("1 records")')
   for checkbox in page.locator('.test-top input').all():checkbox.uncheck()
   page.check('#test-outcomes');page.check('#test-output-schema')
   assert '2 evaluations selected' in page.inner_text('#selection-title')
   page.click('#run-button')
   page.wait_for_function('() => document.getElementById("run-title").textContent.includes("ready")')
   assert page.locator('.result-row').count()==2
   assert page.locator('.result-row .status-pass').count()==2
   with page.expect_download() as info:page.click('#download-report')
   path=Path(temporary)/'downloaded.json';info.value.save_as(path)
   report=json.loads(path.read_text())
   assert set(report['selected'])=={'outcomes','output-schema'}
   assert report['repository']['sha']=='b'*40
   page.click('#nav-history')
   page.wait_for_selector('.history-card')
   assert 'example/review-app' in page.inner_text('#history-list')
   page.click('.history-card button')
   page.wait_for_selector('#run-section:visible')
   page.click('#back-plan')
   page.click('.planner-options summary')
   page.check('#use-llm');page.fill('#planner-model','ollama:fixture')
   page.click('#inspect-button')
   page.wait_for_selector('#analysis-section:visible')
   assert 'LLM-assisted plan' in page.inner_text('#planner-title')
   assert '<img' in page.inner_text('#planner-summary')
   assert not page.locator('#planner-summary img').count()
   assert page.evaluate('window.injected') is None
   page.set_viewport_size({'width':390,'height':844})
   assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), page.evaluate('document.documentElement.scrollWidth')
   page.click('#guide-quick');assert page.locator('#guide').is_visible();page.click('#guide-close')
   page.click('#tab-description');page.fill('#focus','An MCP server and a skill for document review.')
   page.uncheck('#use-llm');page.click('#inspect-button')
   page.wait_for_selector('#analysis-section:visible')
   assert 'provisional' in page.inner_text('#runtime-notes')
   assert page.locator('.test-top .status-ready').count()==0
   assert not errors,errors
   browser.close()
   print('Workbench browser round trip passed')
 finally:
  server.shutdown();server.server_close();server.app.close();thread.join()
