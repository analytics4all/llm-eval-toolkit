'use strict';
const $ = id => document.getElementById(id);
const state = {token:'', analysis:null, analysisId:null, selected:new Set(), filter:'all', mode:'repo', records:[], recordsText:'', schemaText:'', activeRun:null};
const statuses = {pass:'Passed', fail:'Failed', review:'Review', needs_setup:'Needs setup', error:'Error', running:'Running', ready:'Ready to run'};
const needLabels = {repository:'a repository', 'workflow-adapter':'a workflow adapter', 'adversarial-adapter':'an application adversarial harness', 'mcp-connection':'a trusted MCP connection', records:'captured outputs', expectations:'reviewed expected results', schema:'an output schema', source:'source evidence', 'repeated-records':'repeated captures', 'semantic-model':'a local evaluation model'};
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
function badge(status) {return node('span','status-badge status-'+status,statuses[status]||status);}
function progressStep(number) {for(let i=1;i<=3;i++){const el=$('step-'+i); el.classList.toggle('current',i===number); el.classList.toggle('done',i<number);}}
function setMode(mode){state.mode=mode; $('repo-field').hidden=mode!=='repo'; $('focus-optional').textContent=mode==='repo'?'Optional':'Required'; $('tab-repo').classList.toggle('selected',mode==='repo'); $('tab-description').classList.toggle('selected',mode!=='repo'); $('tab-repo').setAttribute('aria-selected',String(mode==='repo')); $('tab-description').setAttribute('aria-selected',String(mode!=='repo')); $('focus').placeholder=mode==='repo'?'For example: check whether resume recommendations stay grounded in the original resume, and whether embedded instructions can change the score.':'Describe the project, its inputs and outputs, and the behavior you want to evaluate.';}
$('tab-repo').addEventListener('click',()=>setMode('repo'));
$('tab-description').addEventListener('click',()=>setMode('description'));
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
 $('type-pills').replaceChildren(...a.types.map(t=>node('span','type-pill',t.label)));
 $('files-stat').textContent=r.files_read;
 $('files-note').textContent=r.omitted_files?r.omitted_files+' excluded by inspection limits':'Supported text files read';
 $('skills-stat').textContent=a.skill_count; $('fixtures-stat').textContent=a.fixture_files;
 $('revision-stat').textContent=r.sha?r.sha.slice(0,8):'Not pinned';
 $('planner-title').textContent=a.planner.mode==='llm'?'LLM-assisted plan · '+a.planner.model:'Evidence-based plan';
 $('planner-summary').textContent=a.planner.summary;
 const notes=[...a.runtime_notes]; if(a.planner.warning)notes.unshift(a.planner.warning);
 $('runtime-notes').replaceChildren(...notes.map(text=>node('li','',text)));
 $('test-count').textContent=a.recommendations.length;
}
function missing(test){return test.needs.filter(need=>{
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
  card.append(top,node('p','test-description',test.description),node('p','test-reason',test.llm_reason||test.reason));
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
 $('run-button').disabled=!selected.length;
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
function showRunView(){document.querySelector('.input-panel').hidden=true;$('analysis-section').hidden=true;$('empty-state').hidden=true;$('run-section').hidden=false;progressStep(3);}
$('run-button').addEventListener('click',async()=>{
 showError('');$('run-button').disabled=true;
 try{
  const start=await api('/api/runs',{analysis_id:state.analysisId,selected:[...state.selected],records_text:state.recordsText,schema_text:state.schemaText,allow_downloads:$('allow-downloads').checked});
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
 $('run-title').textContent=run.status==='running'?'Running your selected tests':run.status==='error'?'Evaluation interrupted':'Your evaluation is ready.';
 $('back-plan').textContent=state.analysis&&state.analysis.repository.name===run.repository.name?'Back to test plan':'Back to workspace';
 $('run-subtitle').textContent=run.repository.name+' · '+(run.repository.sha?run.repository.sha.slice(0,8):'Project description')+' · '+run.results.length+' / '+run.selected.length+' checks complete';
 $('run-progress').max=run.selected.length;$('run-progress').value=run.results.length;
 $('download-report').disabled=run.status!=='completed';
 const counts={pass:0,fail:0,review:0,needs_setup:0,error:0};run.results.forEach(r=>counts[r.status]=(counts[r.status]||0)+1);
 $('result-metrics').replaceChildren(...Object.entries(counts).map(([key,value])=>{const el=node('div','result-metric');el.append(node('strong','',value),node('span','',statuses[key]));return el;}));
 $('run-results').replaceChildren(...run.results.map(result=>{
  const el=node('details','result-row'),summary=node('summary');summary.append(node('span','',result.title),badge(result.status));
  el.append(summary,node('p','',result.summary));
  if(result.details?.length)el.append(node('pre','',JSON.stringify(result.details,null,2)));
  return el;
 }));
 $('run-note').textContent=run.error||'A source review is not a runtime pass. Checks marked “Needs setup” did not measure application behavior. Reports do not authorize a release.';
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
 try{const response=await fetch('/api/config');if(!response.ok)throw new Error('Could not connect to the local workbench.');const config=await response.json();state.token=config.token;$('inspect-button').disabled=false;$('planner-model').value=config.default_model||'';$('provider-note').textContent=config.configured_providers.length?'Configured hosted providers: '+config.configured_providers.join(', ')+'.':'No hosted provider credentials detected. Use a locally installed Ollama model, or keep evidence-based planning.';await refreshHistory(false);}
 catch(error){showError(error.message);$('inspect-button').disabled=true;}
})();
