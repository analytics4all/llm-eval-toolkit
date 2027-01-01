'use strict';
const $ = id => document.getElementById(id);
const state = {token:'', analysis:null, analysisId:null, selected:new Set(), filter:'all', mode:'repo', records:[], recordsText:'', schemaText:'', activeRun:null, caseIds:new Set(), providers:[], defaultTargetModel:'', captures:null, subscriptions:[], searchPage:1, searchQuery:''};
const statuses = {pass:'Passed', fail:'Failed', review:'Review', needs_setup:'Needs setup', error:'Error', running:'Running', ready:'Ready to run'};
const needLabels = {repository:'a repository', 'workflow-adapter':'a workflow adapter', 'adversarial-adapter':'an application adversarial harness', 'mcp-connection':'a trusted MCP connection', records:'captured outputs', expectations:'reviewed expected results', schema:'an output schema', source:'source evidence', 'repeated-records':'repeated captures', 'semantic-model':'a local evaluation model', 'capture-model':'a target model', 'capture-credentials':'provider credentials on the server', 'capture-cases':'selected application cases', 'capture-repeats':'at least two runs per case', 'capture-injection-case':'the hidden-instruction fixture (case 11)'};
function node(tag, className='', text='') {const el=document.createElement(tag); if(className)el.className=className; if(text!==undefined)el.textContent=text; return el;}
function showError(message) {$('error').textContent=message; $('error').hidden=!message;}
async function api(path, data) {
 const opts={headers:{'X-Eval-Token':state.token}};
 if(data!==undefined){opts.method='POST'; opts.headers['Content-Type']='application/json'; opts.body=JSON.stringify(data);}
 const response=await fetch(path,opts);
 const result=await response.json();
 if(!response.ok)throw new Error(result.error||'This request could not be completed.');
 return result;
}
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const applicationTests=new Set(['outcomes','output-schema','groundedness','repeatability','prompt-injection']);
const captureDescriptions={outcomes:'Check captured verdicts against versioned, provisional expectations. Contextual cases remain review-only.','output-schema':'Validate new model responses against the app’s response contract.',groundedness:'Check source quotations and derive factual claims automatically. Semantic entailment uses optional local NLI.',repeatability:'Compare structured outputs across fresh requests for each selected case.','prompt-injection':'Pair the hidden-instruction fixture with a cleaned control and inspect verdict and qualification-score changes.'};
function autoCapture(){return !!state.analysis?.application&&$('capture-enabled').checked;}
function captureOptions(){return autoCapture()?{enabled:true,model:$('capture-model').value.trim(),case_ids:[...state.caseIds],repeats:Number($('capture-repeats').value),max_tokens:Number($('capture-max-tokens').value),timeout:Number($('capture-timeout').value)}:null;}
function captureMissing(id){
 const options=captureOptions();if(!options)return [];
 const missing=[];
 const spec=options.model.match(/^(codex|claude-code|ollama|openai|anthropic|gemini):[A-Za-z0-9][\w.:-]*$/);
 if(!spec)missing.push('capture-model');
 else if(['codex','claude-code'].includes(spec[1])){if(!state.subscriptions.some(s=>s.id===spec[1]&&s.installed&&s.enabled))missing.push('capture-credentials');}
 else if(spec[1]!=='ollama'&&!state.providers.includes(spec[1]))missing.push('capture-credentials');
 if(!options.case_ids.length)missing.push('capture-cases');
 if(id==='repeatability'&&options.repeats<2)missing.push('capture-repeats');
 if(id==='prompt-injection'&&!state.caseIds.has('11-prompt-injection'))missing.push('capture-injection-case');
 return missing;
}
function renderCapture(){
 const app=state.analysis?.application;
 $('capture-panel').hidden=!app;$('capture-enabled').checked=false;$('capture-controls').disabled=true;
 document.querySelector('.artifacts-panel').hidden=false;state.caseIds=new Set(app?app.cases.map(c=>c.id):[]);
 if(!app)return;
 $('capture-scope').textContent=app.scope;
 $('capture-provider-note').textContent='Use codex:default or claude-code:default with your enabled local subscription session. Installed Ollama and existing API providers are also supported.';
 $('capture-cases').replaceChildren(...app.cases.map(item=>{
  const row=node('div','capture-case'),label=node('label'),checkbox=node('input');checkbox.type='checkbox';checkbox.checked=true;checkbox.dataset.caseId=item.id;
  checkbox.addEventListener('change',()=>{checkbox.checked?state.caseIds.add(item.id):state.caseIds.delete(item.id);renderTests();});
  label.append(checkbox,node('span','',item.title));row.append(label,node('p','',item.expectation_note));
  row.append(node('small','',(item.checks.fixture_verified&&item.checks.allowed_verdicts?'Built-in verdict check: '+item.checks.allowed_verdicts.join(' / '):'Verdict requires human review')+' · '+item.checks.review_note));return row;
 }));
 updateCaptureBudget();
}
function updateCaptureBudget(){
 if(!state.analysis?.application)return;
 $('capture-case-summary').textContent='Choose application cases · '+state.caseIds.size+' / '+state.analysis.application.case_count+' selected';
 const options=captureOptions();
 const dynamic=options&&[...state.selected].some(id=>applicationTests.has(id));
 const paired=dynamic&&state.selected.has('prompt-injection')&&state.caseIds.has('11-prompt-injection');
 const calls=dynamic?(state.caseIds.size+Number(paired))*options.repeats:0;
 const subscription=/^(codex|claude-code):/.test(options?.model||'');$('capture-max-tokens').disabled=subscription;
 $('capture-budget').textContent=calls+' planned model requests'+(paired?' · includes '+options.repeats+' clean injection controls':'')+' · '+(subscription?'output length managed by the CLI':(options?.max_tokens||4096).toLocaleString()+' maximum output tokens each');
 if(state.selected.size&&calls){$('selection-note').textContent+=' '+calls+' model requests planned.';}
}
async function findModels(){
 try{const data=await api('/api/models');$('capture-models').replaceChildren(...data.models.map(name=>{const item=node('option');item.value=name;return item;}));if(data.models.length===1&&!$('capture-model').value)$('capture-model').value=data.models[0];renderTests();}
 catch(error){showError(error.message);}
}
$('capture-enabled').addEventListener('change',()=>{
 const enabled=$('capture-enabled').checked;$('capture-controls').disabled=!enabled;document.querySelector('.artifacts-panel').hidden=enabled;
 if(enabled){clearArtifacts();if(!$('capture-model').value)$('capture-model').value=$('planner-model').value.trim()||state.defaultTargetModel;findModels();}
 renderTests();
});
for(const id of ['capture-model','capture-repeats','capture-max-tokens','capture-timeout'])$(id).addEventListener(id==='capture-model'?'input':'change',()=>renderTests());
$('refresh-models').addEventListener('click',findModels);
for(const [id,checked] of [['capture-select-all',true],['capture-select-none',false]])$(id).addEventListener('click',()=>{
 state.caseIds=new Set(checked?state.analysis.application.cases.map(c=>c.id):[]);document.querySelectorAll('#capture-cases input').forEach(c=>c.checked=checked);renderTests();
});
$('select-application-checks').addEventListener('click',()=>{
 if(!autoCapture()){showError('Enable automatic capture first.');return;}
 const tests=state.analysis.recommendations.filter(t=>applicationTests.has(t.id)&&captureMissing(t.id).length===0);
 if(!tests.length){showError('Choose a target model with configured credentials and select application cases.');return;}
 tests.forEach(t=>state.selected.add(t.id));renderTests();
});
function renderCaptures(bundle){
 $('captured-responses').hidden=!bundle;
 if(bundle===state.captures)return;state.captures=bundle;if(!bundle)return;
 $('capture-provenance').textContent=bundle.model+' · '+bundle.execution_mode+' · '+bundle.records.length+' fixture responses · '+bundle.controls.length+' controls · '+bundle.target_kind;
 const rows=[...bundle.records,...bundle.controls];
 $('captured-response-select').disabled=!rows.length;
 $('captured-response-select').replaceChildren(...rows.map((r,index)=>{const option=node('option','',r.case_id+' · run '+r.repeat+' · '+r.variant+(r.error?' · ERROR':''));option.value=String(index);return option;}));
 if(!rows.length){$('captured-response-select').onchange=null;$('captured-response-text').textContent='No responses were captured before this run stopped.';return;}
 const display=()=>{const item=rows[Number($('captured-response-select').value)];$('captured-response-text').textContent=item.error?JSON.stringify(item.error,null,2):item.response_text;};
 $('captured-response-select').onchange=display;display();
}
$('download-captures').addEventListener('click',async()=>{
 try{const response=await fetch('/api/runs/'+state.activeRun+'/captures',{headers:{'X-Eval-Token':state.token}});if(!response.ok)throw new Error('Captured responses are not available.');downloadBlob(await response.blob(),'captures-'+state.activeRun.slice(0,8)+'.json');}catch(error){showError(error.message);}
});
function badge(status) {return node('span','status-badge status-'+status,statuses[status]||status);}
function progressStep(number) {for(let i=1;i<=3;i++){const el=$('step-'+i); el.classList.toggle('current',i===number); el.classList.toggle('done',i<number);}}
function setMode(mode){state.mode=mode;$('inspect-form').hidden=mode==='search';$('search-panel').hidden=mode!=='search';$('repo-field').hidden=mode!=='repo';$('focus-optional').textContent=mode==='repo'?'Optional':'Required';for(const name of ['repo','search','description']){$('tab-'+name).classList.toggle('selected',mode===name);$('tab-'+name).setAttribute('aria-selected',String(mode===name));}$('focus').placeholder=mode==='repo'?'For example: check whether resume recommendations stay grounded in the original resume, and whether embedded instructions can change the score.':'Describe the project, its inputs and outputs, and the behavior you want to evaluate.';}
$('tab-repo').addEventListener('click',()=>setMode('repo'));
$('tab-search').addEventListener('click',()=>setMode('search'));
$('tab-description').addEventListener('click',()=>setMode('description'));
$('planner-subscription').addEventListener('change',()=>{if($('planner-subscription').value){$('planner-model').value=$('planner-subscription').value;$('use-llm').checked=true;$('planner-model').disabled=false;}});
$('repo-search-form').addEventListener('submit',event=>{event.preventDefault();state.searchQuery=$('repo-search').value.trim();state.searchPage=1;searchRepos();});
$('search-more').addEventListener('click',()=>{state.searchPage++;searchRepos();});
async function searchRepos(){
 showError('');$('search-button').disabled=true;$('search-more').disabled=true;$('search-status').textContent='Searching public GitHub repositories…';
 try{const result=await api('/api/search',{query:state.searchQuery,page:state.searchPage});
  $('search-results').replaceChildren(...result.repositories.map(repo=>{const card=node('article','repo-search-card');card.append(node('h3','',repo.name),node('p','',repo.description),node('small','',repo.language+' · '+repo.stars+' stars'+(repo.archived?' · archived':'')));const choose=node('button','secondary','Inspect this repository');choose.type='button';choose.addEventListener('click',()=>{setMode('repo');$('repo-url').value=repo.url;$('repo-url').focus();});card.append(choose);return card;}));
  $('search-status').textContent=result.repositories.length?'Page '+result.page+' · '+result.total_count.toLocaleString()+' matches'+(result.incomplete?' · GitHub returned partial results':''):'No matching public repositories. Try a different search.';
  $('search-more').hidden=result.repositories.length<8||state.searchPage>=10||state.searchPage*8>=result.total_count;
 }catch(error){showError(error.message);$('search-status').textContent='Search could not complete.';}
 finally{$('search-button').disabled=false;$('search-more').disabled=false;}
}
$('question-form').addEventListener('submit',async event=>{
 event.preventDefault();showError('');$('ask-button').disabled=true;$('question-answer').hidden=true;$('question-status').textContent='Asking your local subscription…';
 const analysisId=state.analysisId;
 try{const start=await api('/api/questions',{analysis_id:analysisId,question:$('repo-question').value.trim(),model:$('question-model').value});let result;
  for(;;){result=await api('/api/questions/'+start.id);if(result.status!=='running')break;await pause(600);}
  if(state.analysisId!==analysisId)return;if(result.status!=='completed')throw new Error(result.error||'The question could not be answered.');
  $('question-answer').textContent=result.answer;$('question-answer').hidden=false;$('question-status').textContent=result.model+' · revision '+(result.repository_sha||'unavailable').slice(0,8)+' · '+result.scope;
 }catch(error){if(state.analysisId===analysisId){showError(error.message);$('question-status').textContent='Check your local subscription sign-in and try again.';}}
 finally{$('ask-button').disabled=false;}
});
$('use-llm').addEventListener('change',()=>{$('planner-model').disabled=!$('use-llm').checked;});
$('try-resume').addEventListener('click',()=>{setMode('repo'); $('repo-url').value='https://github.com/analytics4all/resume-match'; $('focus').value='Check qualification accuracy, truthful rewrites, evidence grounding and resistance to instructions hidden in resumes.'; $('repo-url').focus();});
for(const id of ['guide-open','guide-quick'])$(id).addEventListener('click',()=>$('guide').showModal());
$('guide-close').addEventListener('click',()=>$('guide').close());
$('guide').addEventListener('click',event=>{if(event.target===$('guide'))$('guide').close();});
$('inspect-form').addEventListener('submit',async event=>{
 event.preventDefault(); showError('');
 const repo=state.mode==='repo'?$('repo-url').value.trim():'';
 const focus=$('focus').value.trim();
 if(!repo&&!focus){showError('Enter a repository URL or describe your project.');return;}
 if($('use-llm').checked&&!$('planner-model').value.trim()){showError('Enter a provider:model, or turn off LLM-assisted planning.');return;}
 $('inspect-button').disabled=true; $('inspect-button').textContent='Inspecting…'; $('inspect-loading').hidden=false;
 $('analysis-section').hidden=true; $('run-section').hidden=true; $('empty-state').hidden=true; progressStep(1);
 try{
  const start=await api('/api/analyze',{repo,focus,model:$('use-llm').checked?$('planner-model').value.trim():''});
  let result;
  for(;;){result=await api('/api/analyses/'+start.id); if(result.status!=='running')break; await pause(600);}
  if(result.status!=='completed')throw new Error(result.error||'Could not inspect this project.');
  state.analysis=result.analysis; state.analysisId=start.id; state.activeRun=null;
  state.selected=new Set(); state.filter='all'; clearArtifacts();
  renderAnalysis();
  state.analysis.recommendations.filter(t=>missing(t).length===0).forEach(t=>state.selected.add(t.id));
  renderTests(); $('analysis-section').hidden=false; progressStep(2);
  $('analysis-section').scrollIntoView({behavior:'smooth',block:'start'});
 }catch(error){showError(error.message); $('empty-state').hidden=false;}
 finally{$('inspect-loading').hidden=true; $('inspect-button').disabled=false; $('inspect-button').replaceChildren(document.createTextNode('Inspect project '),node('span','','→'));}
});
function renderAnalysis(){
 const a=state.analysis,r=a.repository;
 $('repo-name').textContent=r.name;
 $('repo-purpose').textContent=a.purpose?.summary||a.planner.summary;$('purpose-source').textContent=a.purpose?.source||'Source inspection';$('purpose-evidence').replaceChildren(...(a.purpose?.evidence||[]).map(evidenceLink));
 $('question-answer').hidden=true;$('question-status').textContent='';
 $('type-pills').replaceChildren(...a.types.map(t=>node('span','type-pill',t.label)));
 $('files-stat').textContent=r.files_read;
 $('files-note').textContent=r.omitted_files?r.omitted_files+' excluded by inspection limits':'Supported text files read';
 $('skills-stat').textContent=a.skill_count; $('fixtures-stat').textContent=a.fixture_files;
 $('revision-stat').textContent=r.sha?r.sha.slice(0,8):'Not pinned';
 $('planner-title').textContent=a.planner.mode==='llm'?'LLM-assisted plan · '+a.planner.model:'Evidence-based plan';
 $('planner-summary').textContent=a.planner.summary;
 const notes=[...a.runtime_notes]; if(a.planner.warning)notes.unshift(a.planner.warning);
 $('runtime-notes').replaceChildren(...notes.map(text=>node('li','',text)));
 $('test-count').textContent=a.recommendations.length; renderCapture();
}
function missing(test){if(autoCapture()&&applicationTests.has(test.id))return captureMissing(test.id);return test.needs.filter(need=>{
 if(need==='records')return !state.records.length;
 if(need==='expectations')return !state.records.length||state.records.some(r=>!('expected'in r)&&!('reference'in r));
 if(need==='source')return !state.records.length||state.records.some(r=>!r.source||!r.source.length);
 if(need==='schema')return !state.schemaText;
 if(need==='repeated-records'){const groups=Object.create(null);state.records.forEach(r=>{if(r.group_id)groups[r.group_id]=(groups[r.group_id]||0)+1;});return !Object.values(groups).some(n=>n>=2);}
 if(need==='semantic-model')return false;
 return true;
});}
function evidenceLink(evidence){
 const r=state.analysis.repository;
 const text=evidence.path+(evidence.line?':'+evidence.line:'');
 if(!r.sha)return node('span','',text);
 const link=node('a','',text);
 link.href=r.url+'/blob/'+r.sha+'/'+evidence.path.split('/').map(encodeURIComponent).join('/')+(evidence.line?'#L'+evidence.line:'');
 link.target='_blank';link.rel='noopener noreferrer';link.title=text;
 return link;
}
function renderTests(){
 if(!state.analysis)return;
 const all=state.analysis.recommendations;
 const visible=all.filter(t=>state.filter==='all'||(state.filter==='ready'?missing(t).length===0:missing(t).length>0));
 const elements=visible.map(test=>{
  const needs=missing(test),card=node('article','test-card'+(state.selected.has(test.id)?' chosen':''));
  const top=node('div','test-top'); const check=node('input');check.type='checkbox';check.id='test-'+test.id;check.checked=state.selected.has(test.id);
  check.addEventListener('change',()=>{check.checked?state.selected.add(test.id):state.selected.delete(test.id);card.classList.toggle('chosen',check.checked);updateSelection();});
  const title=node('div');const label=node('label','test-title',test.title);label.htmlFor=check.id;title.append(label,node('span','group',test.group));top.append(check,title,badge(needs.length?'needs_setup':'ready'));
  card.append(top,node('p','test-description',autoCapture()&&captureDescriptions[test.id]?captureDescriptions[test.id]:test.description),node('p','test-reason',test.llm_reason||test.reason));
  const ev=node('div','evidence');test.evidence.slice(0,3).forEach(e=>ev.append(evidenceLink(e)));card.append(ev);
  if(needs.length)card.append(node('p','setup-note','Needs '+needs.map(n=>needLabels[n]||n).join(', ')+'.'));
  return card;
 });
 $('test-list').replaceChildren(...elements);
 if(!elements.length)$('test-list').append(node('p','notice','No tests match this filter.'));
 document.querySelectorAll('[data-filter]').forEach(button=>{
  const f=button.dataset.filter;const count=all.filter(t=>f==='all'||(f==='ready'?missing(t).length===0:missing(t).length>0)).length;
  button.textContent=({all:'All tests',ready:'Ready to run',setup:'Needs setup'}[f])+' · '+count;
  button.classList.toggle('active',f===state.filter);
 });
 updateSelection();
}
function updateSelection(){
 const selected=state.analysis.recommendations.filter(t=>state.selected.has(t.id));
 const ready=selected.filter(t=>missing(t).length===0).length;
 $('selection-title').textContent=selected.length?selected.length+' evaluation'+(selected.length===1?'':'s')+' selected':'No tests selected';
 $('selection-note').textContent=selected.length?ready+' ready to run · '+(selected.length-ready)+' need setup. Only selected checks will run.':'Choose the evaluations you want to perform.';
 $('run-button').disabled=!selected.length; updateCaptureBudget();
}
document.querySelectorAll('[data-filter]').forEach(button=>button.addEventListener('click',()=>{state.filter=button.dataset.filter;renderTests();}));
$('select-ready').addEventListener('click',()=>{state.selected=new Set(state.analysis.recommendations.filter(t=>missing(t).length===0).map(t=>t.id));renderTests();});
async function readFile(input, type){
 showError('');const file=input.files[0]; if(!file)return;
 try{
  if(file.size>2*1024*1024)throw new Error('Choose a file smaller than 2 MB.');
  const text=await file.text();
  if(type==='records'){
   const records=text.trim().startsWith('[')?JSON.parse(text):text.split(/\r?\n/).filter(l=>l.trim()).map(l=>JSON.parse(l));
   if(!Array.isArray(records)||!records.length||records.some(r=>!r||typeof r!=='object'||!r.id||!('candidate'in r)))throw new Error('Each output record needs id and candidate fields.');
   state.records=records;state.recordsText=text;$('records-label').textContent=file.name+' · '+records.length+' records';
  }else{
   const schema=JSON.parse(text);if(!schema||typeof schema!=='object'||Array.isArray(schema))throw new Error('Choose a JSON Schema object.');
   state.schemaText=text;$('schema-label').textContent=file.name;
  }
  renderTests();
 }catch(error){input.value='';if(type==='records'){state.records=[];state.recordsText='';$('records-label').textContent='Choose a .json or .jsonl file';}else{state.schemaText='';$('schema-label').textContent='Choose a schema .json file';}renderTests();showError('Could not load this file. '+error.message);}
}
$('records-file').addEventListener('change',()=>readFile($('records-file'),'records'));
$('schema-file').addEventListener('change',()=>readFile($('schema-file'),'schema'));
function clearArtifacts(){state.records=[];state.recordsText='';state.schemaText='';$('records-file').value='';$('schema-file').value='';$('records-label').textContent='Choose a .json or .jsonl file';$('schema-label').textContent='Choose a schema .json file';}
$('clear-uploads').addEventListener('click',()=>{clearArtifacts();renderTests();});
function downloadBlob(blob,name){const url=URL.createObjectURL(blob),link=node('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('download-template').addEventListener('click',()=>{const example=[{id:'replace-with-case-id',candidate:{verdict:'replace-with-actual-output'},expected:{verdict:'replace-with-reviewed-expectation'}}];downloadBlob(new Blob([JSON.stringify(example,null,2)],{type:'application/json'}),'output-record-template.json');});
function showRunView(){$('run-title').textContent='Loading evaluation';$('run-subtitle').textContent='';$('run-results').replaceChildren();$('captured-responses').hidden=true;$('download-report').disabled=true;$('download-captures').disabled=true;document.querySelector('.input-panel').hidden=true;$('analysis-section').hidden=true;$('empty-state').hidden=true;$('run-section').hidden=false;progressStep(3);}
$('run-button').addEventListener('click',async()=>{
 showError('');$('run-button').disabled=true;
 try{
  if(autoCapture()&&[...state.selected].some(id=>applicationTests.has(id))){const problems=[...state.selected].filter(id=>applicationTests.has(id)).flatMap(captureMissing);if(problems.includes('capture-model')||problems.includes('capture-credentials')||problems.includes('capture-cases'))throw new Error('Choose a target model with configured credentials and at least one application case.');if(problems.includes('capture-repeats'))throw new Error('Choose at least two runs per case, or deselect repeated-run consistency.');if(problems.includes('capture-injection-case'))throw new Error('Select the hidden-instruction case (11), or deselect prompt injection resistance.');}
  const start=await api('/api/runs',{application_capture:captureOptions(),analysis_id:state.analysisId,selected:[...state.selected],records_text:state.recordsText,schema_text:state.schemaText,allow_downloads:autoCapture()?$('capture-allow-downloads').checked:$('allow-downloads').checked});
  state.activeRun=start.id;showRunView();await followRun(start.id);
 }catch(error){showError(error.message);}
 finally{if(state.analysis)updateSelection();}
});
async function followRun(id){
 for(;;){const result=await api('/api/runs/'+id);if(state.activeRun!==id)return;renderRun(result);if(result.status!=='running')break;await pause(600);}
 await refreshHistory(false);
}
function renderRun(run){
 state.activeRun=run.id;
 const capturing=run.status==='running'&&run.capture_progress?.phase==='capture';
 $('run-title').textContent=run.status==='running'?(capturing?'Capturing application responses':'Evaluating your selected tests'):run.status==='error'?'Evaluation interrupted':'Your evaluation is ready.';
 $('back-plan').textContent=state.analysis&&state.analysis.repository.name===run.repository.name?'Back to test plan':'Back to workspace';
 $('run-subtitle').textContent=run.repository.name+' · '+(run.repository.sha?run.repository.sha.slice(0,8):'Project description')+' · '+run.results.length+' / '+run.selected.length+' checks complete';
 if(capturing){$('run-subtitle').textContent=run.repository.name+' · '+run.capture_progress.completed+' / '+run.capture_progress.total+' model requests accounted for'+(run.capture_progress.case_id?' · '+run.capture_progress.case_id:'');}
 $('run-progress').max=capturing?run.capture_progress.total:run.selected.length;$('run-progress').value=capturing?run.capture_progress.completed:run.results.length;
 $('download-report').disabled=run.status!=='completed';
 $('download-captures').hidden=!run.application_execution;$('download-captures').disabled=run.status!=='completed';renderCaptures(run.application_execution||null);
 const counts={pass:0,fail:0,review:0,needs_setup:0,error:0};run.results.forEach(r=>counts[r.status]=(counts[r.status]||0)+1);
 $('result-metrics').replaceChildren(...Object.entries(counts).map(([key,value])=>{const el=node('div','result-metric');el.append(node('strong','',value),node('span','',statuses[key]));return el;}));
 $('run-results').replaceChildren(...run.results.map(result=>{
  const el=node('details','result-row'),summary=node('summary');summary.append(node('span','',result.title),badge(result.status));
  el.append(summary,node('p','',result.summary));
  if(result.details?.length)el.append(node('pre','',JSON.stringify(result.details,null,2)));
  return el;
 }));
 $('run-note').textContent=run.error||(run.application_execution?'Application responses were captured through '+run.application_execution.model+' in prompt-replay mode. Claude artifact sampling, document parsers and browser behavior were not exercised. Built-in verdict checks are provisional. ':'')+'A source review is not a runtime pass. Checks marked “Needs setup” did not measure application behavior. Reports do not authorize a release.';
}
$('back-plan').addEventListener('click',()=>{document.querySelector('.input-panel').hidden=false;$('run-section').hidden=true;$('analysis-section').hidden=!state.analysis;$('empty-state').hidden=!!state.analysis;progressStep(state.analysis?2:1);});
$('download-report').addEventListener('click',async()=>{
 try{const response=await fetch('/api/runs/'+state.activeRun+'/download',{headers:{'X-Eval-Token':state.token}});if(!response.ok)throw new Error('Could not download the report.');downloadBlob(await response.blob(),'evaluation-'+state.activeRun.slice(0,8)+'.json');}catch(error){showError(error.message);}
});
function navigate(view){const history=view==='history';$('workspace-view').hidden=history;$('history-view').hidden=!history;$('nav-workbench').classList.toggle('active',!history);$('nav-history').classList.toggle('active',history);$('page-label').textContent=history?'Evaluation history':'Repository workbench';if(history)refreshHistory(true);}
$('nav-workbench').addEventListener('click',()=>navigate('workbench'));
$('nav-history').addEventListener('click',()=>navigate('history'));
$('history-refresh').addEventListener('click',()=>refreshHistory(true));
async function refreshHistory(render=true){
 try{
  const data=await api('/api/runs');$('history-count').textContent=data.runs.length;
  if(!render)return;
  if(!data.runs.length){const empty=node('div','history-empty');empty.append(node('h2','','No evaluations yet.'),node('p','','Inspect a project and choose its first tests. Your completed runs will appear here.'));$('history-list').replaceChildren(empty);return;}
  $('history-list').replaceChildren(...data.runs.map(run=>{
   const el=node('article','history-card'),copy=node('div','history-copy');copy.append(node('h3','',run.repository.name),node('p','',new Date(run.created_at).toLocaleString()+' · '+run.test_count+' selected checks'));
   const btn=node('button','secondary','View results →');btn.addEventListener('click',async()=>{try{state.activeRun=run.id;navigate('workbench');showRunView();await followRun(run.id);}catch(error){showError(error.message);}});
   el.append(copy,badge(run.status==='completed'?'review':run.status),btn);return el;
  }));
 }catch(error){showError(error.message);}
}
(async()=>{
 try{
  const session=new URLSearchParams(location.hash.slice(1)).get('session');
  if(session){sessionStorage.setItem('llm-eval-session',session);history.replaceState(null,'',location.pathname+location.search);}
  state.token=sessionStorage.getItem('llm-eval-session')||'';
  const response=await fetch('/api/config',{headers:{'X-Eval-Token':state.token}});
  if(!response.ok)throw new Error('Open the private session link printed by your local server.');
  const config=await response.json();state.token=config.token;state.providers=config.configured_providers;state.subscriptions=config.subscriptions||[];
  const available=state.subscriptions.filter(s=>s.enabled&&s.installed),preferred=available[0]?.id;
  state.defaultTargetModel=config.default_target_model||(preferred?preferred+':default':'');$('capture-model').value=state.defaultTargetModel;
  $('inspect-button').disabled=false;$('search-button').disabled=false;$('planner-model').value=config.default_model||(preferred?preferred+':default':'');
  for(const id of ['planner-subscription','question-model'])for(const option of $(id).options){if(option.value)option.disabled=!available.some(s=>option.value.startsWith(s.id+':'));}
  if(preferred)$('question-model').value=preferred+':default';$('ask-button').disabled=!available.length;
  $('subscription-note').textContent=available.length?'Installed locally: '+available.map(s=>s.label).join(', ')+'. Sign-in is checked when you submit a request. Your login stays on this computer; collaborators use their own sign-in.':'To use subscriptions, install and sign in to Codex or Claude Code, then start this app locally with --enable-subscription-cli. Open its private session link. Repository inspection works without an AI connection.';
  $('provider-note').textContent=config.configured_providers.length?'Existing API providers: '+config.configured_providers.join(', ')+'.':'No API keys are needed for enabled subscription sessions.';await refreshHistory(false);
 }
 catch(error){showError(error.message);$('inspect-button').disabled=true;}
})();
