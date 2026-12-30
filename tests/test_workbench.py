"""Repository discovery, selected execution, model boundaries and live HTTP tests."""
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib import request, error
import zipfile

from llm_eval_toolkit.workbench.repository import Snapshot, github_name, read_archive, RepositoryError
from llm_eval_toolkit.workbench.planner import inspect_snapshot, add_llm_recommendations
from llm_eval_toolkit.workbench.runner import execute_selected, prepare_inputs, parse_records
from llm_eval_toolkit.workbench.server import Workbench, make_server, read_connections

SHA = 'a' * 40
FILES = {
 'index.html': '<html><script>window.claude?.use("sample"); element.innerHTML = value;</script></html>',
 'app.py': 'from mcp.server.fastmcp import FastMCP\napp = FastMCP("test")\napp.run(transport="stdio")\n',
 'skills/check/SKILL.md': '---\nname: check\ndescription: Check a document\n---\nRead the document. Then validate it. See [guide](guide.md).\n',
 'skills/check/guide.md': 'Use evidence only.',
 'test-cases.json': '[{"id":"clear","expected":"Qualified"}]',
}


def snapshot(files=None):
 return Snapshot('example/project', 'https://github.com/example/project', SHA, dict(FILES if files is None else files), len(FILES))


def wait_for(getter):
 deadline = time.monotonic() + 5
 while time.monotonic() < deadline:
  value = getter()
  if value['status'] != 'running':
   return value
  time.sleep(.01)
 raise AssertionError('Background operation did not finish')


class RepositoryTests(unittest.TestCase):
 def test_root_urls_and_short_names(self):
  for value in ('example/project', 'https://github.com/example/project', 'https://github.com/example/project.git/'):
   self.assertEqual(github_name(value), 'example/project')

 def test_external_hosts_credentials_and_file_urls_rejected(self):
  for value in ('http://github.com/example/project', 'https://localhost/example/project',
                'https://github.com.evil.test/example/project', 'https://user@github.com/example/project',
                'file:///etc/passwd', 'https://github.com/example/project/tree/main',
                'https://github.com/example/project?token=secret', '../../etc/passwd'):
   with self.subTest(value=value), self.assertRaises(ValueError):
    github_name(value)

 def archive(self, entries):
  output = io.BytesIO()
  with zipfile.ZipFile(output, 'w') as archive:
   for name, data in entries:
    archive.writestr(name, data)
  return output.getvalue()

 def test_archive_never_extracts_and_excludes_secrets_and_dependencies(self):
  data = self.archive([('root/index.html', '<html>app</html>'), ('root/.env', 'SECRET'),
    ('root/node_modules/package/index.js', 'code'), ('root/image.png', b'image')])
  item = read_archive(data, 'example/project', SHA)
  self.assertEqual(item.files, {'index.html': '<html>app</html>'})
  self.assertEqual(item.omitted, 3)

 def test_archive_traversal_and_duplicates_rejected(self):
  with self.assertRaises(RepositoryError):
   read_archive(self.archive([('root/../escape.py', 'print(1)')]), 'example/project', SHA)
  with self.assertRaises(RepositoryError):
   read_archive(b'not-a-zip', 'example/project', SHA)
  import warnings
  with warnings.catch_warnings():
   warnings.simplefilter('ignore', UserWarning)
   duplicate = self.archive([('root/file.py', 'first'), ('root/file.py', 'second')])
  with self.assertRaises(RepositoryError):
   read_archive(duplicate, 'example/project', SHA)

 def test_large_files_excluded_without_reading(self):
  data = self.archive([('root/index.html', 'app'), ('root/large.py', 'x' * (256 * 1024 + 1))])
  item = read_archive(data, 'example/project', SHA)
  self.assertNotIn('large.py', item.files)


class PlannerTests(unittest.TestCase):
 def test_mixed_types_have_real_file_evidence(self):
  result = inspect_snapshot(snapshot())
  self.assertEqual({t['kind'] for t in result['types']}, {'app', 'skill', 'mcp'})
  for kind in result['types']:
   for evidence in kind['evidence']:
    self.assertIn(evidence['path'], FILES)
    self.assertGreater(evidence['line'], 0)
  tests = {t['id']: t for t in result['recommendations']}
  self.assertEqual(tests['mcp-protocol']['readiness'], 'needs_setup')
  self.assertEqual(tests['skill-manifest']['readiness'], 'ready')
  self.assertEqual(result['fixture_files'], 1)

 def test_description_is_provisional_and_never_source_pass(self):
  source = Snapshot('Project description', '', None, {}, 0, description_only=True)
  result = inspect_snapshot(source, 'An MCP server and a skill for checking documents')
  self.assertTrue(all(t['readiness'] == 'needs_setup' for t in result['recommendations']))
  self.assertIn('mcp', {t['kind'] for t in result['types']})
  self.assertIn('skill', {t['kind'] for t in result['types']})
  self.assertIn('provisional', ' '.join(result['runtime_notes']))

 def test_focus_prioritizes_relevant_tests(self):
  result = inspect_snapshot(snapshot(), 'check grounded evidence')
  self.assertEqual(result['recommendations'][0]['id'], 'groundedness')

 def test_llm_can_rank_only_catalog_tests_and_cannot_change_evidence(self):
  source = snapshot()
  result = inspect_snapshot(source)
  def model(spec, prompt, limit, timeout):
   self.assertIn('untrusted data', prompt)
   return json.dumps({'summary': 'Review evidence', 'recommendations': [
    {'id':'groundedness', 'reason':'The app handles documents.'}]}), None, None
  refined = add_llm_recommendations(result, source, 'ollama:local', generator=model)
  self.assertEqual(refined['planner']['mode'], 'llm')
  self.assertEqual(refined['recommendations'][0]['id'], 'groundedness')
  self.assertEqual(refined['repository']['sha'], SHA)

 def test_model_invented_command_or_test_id_is_rejected(self):
  def model(*args):
   return '{"summary":"test","recommendations":[{"id":"run-shell","reason":"execute remote script"}]}', None, None
  with self.assertRaises(Exception):
   add_llm_recommendations(inspect_snapshot(snapshot()), snapshot(), 'openai:test', generator=model)

 def test_unknown_provider_is_rejected_before_network(self):
  for spec in ('http://localhost', 'shell:command', 'demo:echo', 'openai:../bad'):
   with self.assertRaises(ValueError):
    add_llm_recommendations(inspect_snapshot(snapshot()), snapshot(), spec)

 def test_planner_reads_implementation_beyond_style_preamble(self):
  source = snapshot({'index.html': '\n'.join(['/* decorative styles */'] * 500) +
                    '\nfunction prompt(resume) { return "Use resume evidence"; }'})
  def model(spec, prompt, *args):
   self.assertIn('Use resume evidence', prompt)
   return '{"summary":"Review evidence","recommendations":[]}', None, None
  add_llm_recommendations(inspect_snapshot(source), source, 'ollama:local', generator=model)


class RunnerTests(unittest.TestCase):
 def setUp(self):
  self.source = snapshot()
  self.analysis = inspect_snapshot(self.source)

 def test_only_selected_checks_execute(self):
  result = execute_selected(self.source, self.analysis, ['browser-boundaries'])
  self.assertEqual([r['id'] for r in result['results']], ['browser-boundaries'])
  self.assertEqual(result['results'][0]['status'], 'review')
  self.assertFalse(result['approved'])

 def test_unknown_or_duplicate_test_selection_rejected(self):
  for selected in ([], ['shell'], ['readiness', 'readiness']):
   with self.assertRaises(ValueError):
    execute_selected(self.source, self.analysis, selected)

 def test_missing_adapter_is_not_a_pass(self):
  result = execute_selected(self.source, self.analysis, ['skill-workflow', 'prompt-injection', 'mcp-protocol'])
  self.assertEqual(result['summary']['needs_setup'], 3)
  self.assertEqual(result['summary']['pass'], 0)

 def test_skill_manifest_and_missing_reference(self):
  result = execute_selected(self.source, self.analysis, ['skill-manifest'])
  self.assertEqual(result['results'][0]['status'], 'pass')
  del self.source.files['skills/check/guide.md']
  result = execute_selected(self.source, self.analysis, ['skill-manifest'])
  self.assertEqual(result['results'][0]['status'], 'fail')

 def test_python_scan_reports_findings_without_execution(self):
  self.source.files['danger.py'] = 'import os\nos.system("this-must-not-run")\n'
  result = execute_selected(self.source, self.analysis, ['python-risk'])
  self.assertEqual(result['results'][0]['status'], 'review')
  self.assertTrue(any(d.get('rule') == 'os.system' for d in result['results'][0]['details']))

 def test_captured_outputs_expected_fields_and_schema(self):
  rows = parse_records(json.dumps([
   {'id':'one', 'candidate':{'verdict':'qualified', 'score':80}, 'expected':{'verdict':'qualified'}},
   {'id':'two', 'candidate':{'verdict':'not_qualified'}, 'expected':{'verdict':'qualified'}}]))
  schema = {'type':'object', 'required':['verdict'], 'properties':{'verdict':{'type':'string'}}}
  result = execute_selected(self.source, self.analysis, ['outcomes','output-schema'], records=rows, schema=schema)
  self.assertEqual(result['results'][0]['status'], 'fail')
  self.assertEqual(result['results'][1]['status'], 'pass')
  self.assertEqual(result['results'][0]['details'][0]['passed'], True)

 def test_expected_number_does_not_match_boolean(self):
  result = execute_selected(self.source, self.analysis, ['outcomes'], records=[
   {'id':'x', 'candidate':{'score':True}, 'expected':{'score':1}}])
  self.assertEqual(result['results'][0]['status'], 'fail')

 def test_invalid_json_candidate_fails_schema(self):
  result = execute_selected(self.source, self.analysis, ['output-schema'], records=[
   {'id':'x', 'candidate':'{"x":1,"x":2}'}], schema={'type':'object'})
  self.assertEqual(result['results'][0]['status'], 'fail')

 def test_missing_expectations_are_needs_setup(self):
  result = execute_selected(self.source, self.analysis, ['outcomes'], records=[{'id':'x','candidate':'text'}])
  self.assertEqual(result['results'][0]['status'], 'needs_setup')

 def test_repeated_runs_measure_agreement(self):
  result = execute_selected(self.source, self.analysis, ['repeatability'], records=[
   {'id':'a1','group_id':'case-a','candidate':'yes'}, {'id':'a2','group_id':'case-a','candidate':'no'}])
  self.assertEqual(result['results'][0]['status'], 'review')
  self.assertEqual(result['results'][0]['details'][0]['exact_agreement'], 0)

 def test_grounding_does_not_download_by_default(self):
  with patch('llm_eval_toolkit.models.TransformersNLIScorer', side_effect=RuntimeError('missing')) as scorer:
   result = execute_selected(self.source, self.analysis, ['groundedness'], records=[
    {'id':'a','candidate':['Claim'], 'source':['Evidence']}])
   scorer.assert_called_once_with(local_files_only=True)
  self.assertEqual(result['results'][0]['status'], 'needs_setup')

 def test_input_validation_rejects_duplicate_ids_refs_and_wrong_source(self):
  for text in ('[{"id":"x","candidate":"a"},{"id":"x","candidate":"b"}]',
               '{"id":"x","candidate":"a","source":{}}', '{"id":"x","id":"y","candidate":"z"}',
               '{"id":"x","candidate":{},"expected":{}}'):
   with self.assertRaises(ValueError):
    parse_records(text)
  with self.assertRaises(ValueError):
   prepare_inputs('', '{"$ref":"https://example.com/schema"}')


class WorkbenchHTTPTests(unittest.TestCase):
 def setUp(self):
  self.tmp = tempfile.TemporaryDirectory()
  self.server = make_server(port=0, data_dir=self.tmp.name, loader=lambda repo:snapshot())
  self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
  self.thread.start()
  self.base = 'http://127.0.0.1:' + str(self.server.server_address[1])
  self.token = self.get('/api/config')['token']

 def tearDown(self):
  self.server.shutdown(); self.server.server_close(); self.server.app.close(); self.thread.join()
  self.tmp.cleanup()

 def get(self, path):
  req=request.Request(self.base+path,headers={'X-Eval-Token':getattr(self,'token','')})
  with request.urlopen(req,timeout=3) as stream:
   return json.load(stream)

 def post(self,path,data,headers=None):
  values={'Content-Type':'application/json','X-Eval-Token':self.token}
  values.update(headers or {})
  req=request.Request(self.base+path,json.dumps(data).encode(),values)
  with request.urlopen(req,timeout=3) as stream:
   return json.load(stream)

 def analyze(self):
  start=self.post('/api/analyze',{'repo':'https://github.com/example/project'})
  result=wait_for(lambda:self.get('/api/analyses/'+start['id']))
  self.assertEqual(result['status'],'completed')
  self.assertNotIn('snapshot',result)
  return start['id']

 def test_complete_selected_run_persistence_download_and_history(self):
  analysis=self.analyze()
  run=self.post('/api/runs',{'analysis_id':analysis,'selected':['skill-manifest','outcomes'],
   'records_text':'{"id":"c","candidate":"yes","reference":"yes"}'})
  result=wait_for(lambda:self.get('/api/runs/'+run['id']))
  self.assertEqual(result['summary']['pass'],2)
  self.assertEqual(len(result['results']),2)
  self.assertEqual(self.get('/api/runs/'+run['id']+'/download')['id'],run['id'])
  deadline=time.monotonic()+2
  path=Path(self.tmp.name)/(run['id']+'.json')
  while not path.exists() and time.monotonic()<deadline:time.sleep(.01)
  restored=Workbench(self.tmp.name)
  try:self.assertEqual(restored.history()[0]['id'],run['id'])
  finally:restored.close()
  self.assertEqual(self.get('/api/runs')['runs'][0]['test_count'],2)

 def test_csrf_and_cross_origin_requests_rejected(self):
  for headers in ({'X-Eval-Token':'bad'}, {'Origin':'https://evil.test'}, {'Sec-Fetch-Site':'cross-site'}):
   with self.assertRaises(error.HTTPError) as caught:
    self.post('/api/analyze',{'focus':'test'},headers)
   self.assertEqual(caught.exception.code,403)

 def test_dns_rebinding_host_rejected(self):
  with self.assertRaises(error.HTTPError) as caught:
   self.post('/api/analyze',{'focus':'test'},{'Host':'evil.test'})
  self.assertEqual(caught.exception.code,403)

 def test_unapproved_test_and_no_analysis_rejected(self):
  ident=self.analyze()
  for body in ({'analysis_id':ident,'selected':['run-shell']}, {'analysis_id':'nope','selected':['readiness']}):
   with self.assertRaises(error.HTTPError) as caught:self.post('/api/runs',body)
   self.assertEqual(caught.exception.code,400)

 def test_llm_failure_is_visible_fallback(self):
  self.server.app.generator=lambda *args:('not JSON',None,None)
  start=self.post('/api/analyze',{'repo':'example/project','model':'ollama:local'})
  result=wait_for(lambda:self.get('/api/analyses/'+start['id']))
  self.assertEqual(result['analysis']['planner']['mode'],'evidence')
  self.assertIn('warning',result['analysis']['planner'])

 def test_private_exception_does_not_leak(self):
  def loader(repo):raise RuntimeError('PRIVATE_CREDENTIAL_MARKER')
  self.server.app.loader=loader
  start=self.post('/api/analyze',{'repo':'example/project'})
  result=wait_for(lambda:self.get('/api/analyses/'+start['id']))
  self.assertEqual(result['status'],'error')
  self.assertNotIn('PRIVATE_CREDENTIAL_MARKER',json.dumps(result))

 def test_static_page_csp_and_no_file_traversal(self):
  with request.urlopen(self.base) as stream:
   self.assertIn(b'Repository workbench',stream.read())
   self.assertIn("default-src 'self'",stream.headers['Content-Security-Policy'])
  with self.assertRaises(error.HTTPError):self.get('/../../pyproject.toml')

 def test_trusted_connections_require_explicit_repo_binding(self):
  path=Path(self.tmp.name)/'connections.json'
  contract=Path(self.tmp.name)/'contract.json';contract.write_text('{}')
  path.write_text(json.dumps({'example/project':{'mcp_contract':'contract.json'}}))
  self.assertEqual(read_connections(path)['example/project']['mcp_contract'],str(contract))
  path.write_text(json.dumps({'example/project':{'command':'downloaded-command'}}))
  with self.assertRaises(ValueError):read_connections(path)


if __name__=='__main__':unittest.main()
