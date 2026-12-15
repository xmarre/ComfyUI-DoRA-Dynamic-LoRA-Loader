import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";

async function fixture() {
  const app = {registerExtension(){},graph:{_nodes:[],links:{}}};
  let revision=10;
  const calls=[];
  const listeners=new Map();
  const browser={addEventListener:(name,fn)=>listeners.set(name,fn),
    removeEventListener:(name,fn)=>{if(listeners.get(name)===fn)listeners.delete(name);}};
  const state={version:3,characters:[{id:"c",name:"C",prompts:["a","b"].map(id=>({
    id,name:id,positive:id,text_boxes:[{role:"positive",slot:"default",text:id}]
  }))}]};
  const api={async fetchApi(path,opts){
    if (!path.includes("/semantic-box"))return {ok:true,json:async()=>({...structuredClone(state),revision,user_id:"default"})};
    const body=JSON.parse(opts.body);
    const id=path.split("/").at(-2);
    calls.push({body,id});
    await api.pause;
    if (api.fail)return {ok:false,status:409,json:async()=>({error:"conflicting edit"})};
    if (body.expected_revision!==revision)return {ok:false,status:409,json:async()=>({error:"revision conflict"})};
    assert.equal(body.expected_revision,revision);
    const prompt=state.characters[0].prompts.find(p=>p.id===id);
    prompt.positive=body.text;
    Object.assign(prompt.text_boxes[0],{text:body.text,semantic_document:body.semantic_document});
    const previous=revision++;
    if (api.compact) return {ok:true,json:async()=>({kind:"semantic_box_receipt_v1",previous_revision:previous,
      revision,user_id:"default",character_id:"c",prompt_id:id,box:structuredClone(prompt.text_boxes[0]),
      positive:prompt.positive,negative:prompt.negative??""})};
    return {ok:true,json:async()=>({...structuredClone(state),revision,user_id:"default"})};
  }};
  let source=await readFile(new URL("../web/dora_state_manager.js",import.meta.url),"utf8");
  source=source.replace(/^import .*$/gm,"");
  const h=Function("app","api","requestAnimationFrame","window",source+
    "\nreturn {stateLibraryClient,editBox,restoreBox,prepareStateManagerQueuePayload,flushBoxes};")(app,api,()=>1,browser);
  h.stateLibraryClient.state=structuredClone(state);
  h.stateLibraryClient.revision=revision;
  const w=(name,value)=>({name,value});
  const manager={id:1,type:"State Manager",comfyClass:"State Manager",__dsm:{state:structuredClone(state),uiState:{}},
    widgets:[w("selected_character_id","c"),w("selected_prompt_id","a")],outputs:[{name:"state_control",links:[10]}]};
  const n={id:2,type:"State Manager Text Box",properties:{},inputs:[{name:"state_control",link:10}],
    widgets:[w("role","positive"),w("state_slot","default"),w("text","a")],getInputNode:()=>manager,
    __center:{status(s){n.status=s;},invalid:()=>false,load(t,d,s){n.__semantic=d;n.status=s;}}};
  app.graph={_nodes:[manager,n],getNodeById:()=>n,links:{10:{target_id:2,target_slot:0}}};
  n.graph=manager.graph=app.graph;
  h.stateLibraryClient.nodes.add(manager);
  const select=id=>{manager.widgets[1].value=id;h.restoreBox(n,manager);};
  select("a");
  async function queue(){
    const payload={output:{1:{inputs:{}},2:{inputs:{text:"old",role:"positive",state_slot:"default",state_control:["1",7]}}}};
    await h.prepareStateManagerQueuePayload(payload,0,1);
    return payload.output[2].inputs;
  }
  return {api,calls,select,queue,n,manager,listeners,state:h.stateLibraryClient,
    remoteEdit:()=>{state.characters[0].prompts[1].text_boxes[0].text="remote B";state.characters[0].prompts[1].positive="remote B";revision++;},restore:()=>h.restoreBox(n,manager),edit:(...args)=>h.editBox(n,...args),flush:h.flushBoxes};
}

test("debounce coalesces, immediate queue waits, later edits cannot mutate a job",async()=>{
  const {calls,queue,edit,n}=await fixture();
  for(let i=0;i<100;i++)edit("edited",{version:1,id:"d",gain:i});
  const first=await queue();
  assert.equal(first.text,"edited");
  assert.equal(calls.length,1);
  assert.equal(calls[0].body.semantic_document.gain,99);
  assert.equal(n.status,"Saved");
  edit("",null);
  assert.equal((await queue()).text,"");
  assert.equal(first.text,"edited");
  assert.equal(JSON.parse(first.semantic_snapshot).expected_box.text,"edited");
});

test("in-flight edits stay bound to A when switching to B",async()=>{
  const {api,calls,select,edit,flush,n}=await fixture();
  let release;
  api.pause=new Promise(resolve=>release=resolve);
  edit("old");
  const pending=flush();
  await new Promise(resolve=>setTimeout(resolve,5));
  edit("new");
  select("b");edit("another");
  release();await pending;
  assert.deepEqual(calls.filter(c=>c.id==="a").map(c=>c.body.text),["old","new"]);
  assert.deepEqual(calls.filter(c=>c.id==="b").map(c=>c.body.text),["another"]);
  assert.equal(n.widgets[2].value,"another");
  select("a");assert.equal(n.widgets[2].value,"new");
});

test("an overlapping revision blocks submission and retains the draft",async()=>{
  const {api,queue,select,edit,n}=await fixture();
  api.fail=true;edit("local");
  await assert.rejects(queue(),/Conflict/);
  select("b");select("a");
  assert.equal(n.widgets[2].value,"local");
  assert.match(n.status,/Conflict/);
});

test("migration keeps explicit gains, filters, stages and dynamic expansion literals",async()=>{
  const {migrate}=await import("../web/semantic/center.js");
  const source={version:1,id:"d",groups:[],anchors:[],encoder:{occurrences:"all",inline_weights:false},options:{gain:1}};
  const doc=migrate(source,"red, __wave__", {targets:"color: red\npose: __wave__ | waving",occurrences:"first",inline_weights:true},
    {gain:7,groups:"pose",group_gains:"pose=4",group_overrides:"pose: stage=planner_only sigma_end=0.2"});
  assert.equal(doc.groups[0].enabled,false);
  assert.deepEqual(doc.groups[1].overrides,{gain:4,stage:"planner_only",sigma_end:.2});
  assert.equal(doc.options.gain,7);
  assert.equal(doc.encoder.inline_weights,true);
  assert.equal(doc.anchors[2].phrase,"waving");
  assert.equal(doc.anchors[1].mode,"first");
  assert.equal(doc.anchors[1].from,5);
  assert.equal(source.groups.length,0);
});

test("clean editor follows a same-slot authoritative update, dirty draft does not",async()=>{
  const {state,n,restore,edit}=await fixture();
  const box=state.state.characters[0].prompts[0].text_boxes[0];
  box.text="external";
  restore();
  assert.equal(n.widgets[2].value,"external");
  edit("local");
  box.text="another writer";
  restore();
  assert.equal(n.widgets[2].value,"local");
});

test("preset switch during save rejects the in-progress queue",async()=>{
  const {api,select,edit,queue,calls}=await fixture();
  let release;
  api.pause=new Promise(resolve=>release=resolve);
  edit("A draft");
  const pending=queue();
  const rejection=assert.rejects(pending,/Preset changed during save/);
  while(!calls.length)await new Promise(resolve=>setTimeout(resolve,1));
  select("b");
  release();
  await rejection;
  assert.equal(calls[0].id,"a");
  assert.equal((await queue()).text,"b");
});


test("pending drafts install a browser exit warning and remove it after acknowledgement",async()=>{
  const {edit,flush,listeners}=await fixture();
  assert.equal(listeners.has("beforeunload"),false);
  edit("unsaved");
  const handler=listeners.get("beforeunload");
  assert.equal(typeof handler,"function");
  let prevented=false;
  handler({preventDefault(){prevented=true;}});
  assert.equal(prevented,true);
  await flush();
  assert.equal(listeners.has("beforeunload"),false);
});

test("library user switch during queue preparation is rejected",async()=>{
  const {queue,state}=await fixture();
  const pending=queue();
  state.userId="other";
  await assert.rejects(pending,/user changed during save/);
});

test("plain boxes keep legacy queue transport and allow programmatic values",async()=>{
  const {queue,n}=await fixture();
  n.widgets[2].value="programmatic";
  const inputs=await queue();
  assert.equal(inputs.text,"a");
  assert.equal(inputs.semantic_snapshot,undefined);
});

test("failed draft in another preset does not block the selected preset",async()=>{
  const {api,select,edit,queue}=await fixture();
  api.fail=true;
  edit("failed A");
  await assert.rejects(queue(),/Conflict/);
  select("b");
  assert.equal((await queue()).text,"b");
});

test("CRLF authoring coordinates round-trip without changing persisted text",async()=>{
  const {editorCoordinates,persistedCoordinates}=await import("../web/semantic/center.js");
  const text="line\r\nred";
  const doc={anchors:[{id:"a",from:6,to:9,group:"g",mode:"selected"}]};
  const internal=editorCoordinates(text,doc);
  assert.equal(internal.text,"line\nred");
  assert.deepEqual(internal.doc.anchors[0],{id:"a",from:5,to:8,group:"g",mode:"selected"});
  assert.deepEqual(persistedCoordinates(internal.text,internal.doc,internal.separator),{text,doc});
});

test("compact acknowledgements patch only the addressed slot and keep queue current",async()=>{
  const {api,edit,queue,state,n}=await fixture();
  api.compact=true;
  edit("updated");
  assert.equal((await queue()).text,"updated");
  assert.equal(n.status,"Saved");
  assert.equal(state.state.characters[0].prompts[1].text_boxes[0].text,"b");
  assert.equal(state.revision,11);
});

test("unrelated remote revision retries the unchanged box once",async()=>{
  const {api,calls,remoteEdit,edit,queue,state}=await fixture();
  api.compact=true;
  remoteEdit();
  edit("updated A");
  assert.equal((await queue()).text,"updated A");
  assert.equal(calls.length,2);
  assert.equal(state.state.characters[0].prompts[1].text_boxes[0].text,"remote B");
});

test("switching from semantic to text-only and back queues the exact selected box without new writes",async()=>{
  const {edit,flush,select,queue,calls,n}=await fixture();
  const doc={version:1,id:"a-doc",groups:[],anchors:[],options:{},encoder:{}};
  n.outputs=[{links:[]},{links:[20]},{links:[21]}];
  edit("annotated A",doc);await flush();
  const a=await queue();
  assert.deepEqual(JSON.parse(a.semantic_snapshot).expected_box,{text:"annotated A",semantic_document:doc});
  select("b");
  assert.equal(n.__semantic,null);
  assert.equal(n.widgets[2].value,"b");
  const b=await queue();
  assert.deepEqual(JSON.parse(b.semantic_snapshot).expected_box,{text:"b",semantic_document:null});
  assert.equal(calls.length,1);
  select("a");
  assert.deepEqual(n.__semantic,doc);
  assert.deepEqual(JSON.parse((await queue()).semantic_snapshot).expected_box,{text:"annotated A",semantic_document:doc});
  assert.equal(calls.length,1);
});
