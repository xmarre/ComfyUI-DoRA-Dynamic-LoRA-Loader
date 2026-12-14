// Use the pinned editor contract fixture, or pass real object_info JSON as the first argument.
import {chromium} from "playwright";
import {readFile} from "node:fs/promises";
import assert from "node:assert/strict";
const field=(type,def,extra={})=>[type,{default:def,...extra}];
const fixture={
  Krea2SemanticTextEncode:{input:{required:{case_sensitive:field("BOOLEAN",true),whole_word:field("BOOLEAN",true),
    occurrences:field(["all","first"],"all"),counterfactual:field(["none","remove","replace"],"none"),replacement:field("STRING","")},
    optional:{inline_weights:field("BOOLEAN",false),counterfactual_groups:field("STRING",""),semantic_selection:["SEMANTIC_SELECTION_V1",{forceInput:true}]}}},
  Krea2TokenGuidance:{input:{required:{enabled:field("BOOLEAN",true),mode:field(["independent_residual","selective_log_odds"],"independent_residual"),
    gain:field("FLOAT",1,{min:2**-8,max:2**8}),sigma_start:field("FLOAT",1,{min:0,max:1}),sigma_end:field("FLOAT",0,{min:0,max:1}),
    schedule:field(["constant","linear"],"constant"),stage_scope:field(["inherit","all","planner_only","refinement_only","intermediate_only","final_only","planner_and_intermediate"],"inherit"),
    blocks:field("STRING","all"),budget:field(["independent","shared_with_asag"],"independent"),execution:field(["partitioned","partitioned_spark"],"partitioned")},
    optional:{strength:field("FLOAT",0,{min:-8,max:8}),residual_parameterization:field(["gain","signed_coefficient"],"gain"),
    residual_coefficient:field("FLOAT",0,{min:-8,max:8}),semantic_policy:["SEMANTIC_POLICY_V1",{forceInput:true}]}}}
};
const browser=await chromium.launch({executablePath:process.env.CHROMIUM || undefined,args:["--no-sandbox"]});
try {
  const page=await browser.newPage();
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  page.on("console",m=>{if(m.type()==="error")console.error(m.text());});
  page.setDefaultTimeout(4000);
  await page.route("http://localhost/**",async route=>{
    const file=new URL(route.request().url()).pathname.slice(1);
    if(!file)return route.fulfill({contentType:"text/html",body:"<body></body>"});
    return route.fulfill({contentType:"text/javascript",body:await readFile(new URL("../web/semantic/"+file,import.meta.url))});
  });
  await page.goto("http://localhost/");
  await page.evaluate(async schema=>{
    const {mount}=await import("/center.js");
    const api=new EventTarget();
    api.fetchApi=async()=>({json:async()=>schema});
    const node={properties:{},addDOMWidget(n,t,root){document.body.append(root);return {};}};
    const widget={value:"red, __wave__, red"};
    const center=mount(node,widget,api,{change:(text,doc)=>{widget.value=text;window.latest={text,doc};window.writes=(window.writes||0)+1;},retry:()=>{}});
    window.center=center;window.node=node;window.widget=widget;
    await center.load(widget.value,null,"Local workflow");
  }, process.argv[2]?JSON.parse(await readFile(process.argv[2],"utf8")):fixture);
  const click=name=>page.getByRole("button",{name,exact:true}).click();
  await click("Semantic mode");await click("+ Group");
  const content=page.locator(".cm-content");
  await content.focus();
  await page.keyboard.press("Control+Home");
  await page.keyboard.press("Control+Shift+ArrowRight");
  await click("Assign selection");
  assert.equal(await page.evaluate(()=>latest.doc.anchors.length),1);
  await click("Undo");assert.equal(await page.evaluate(()=>latest.doc.anchors.length),0);
  await click("Redo");assert.equal(await page.evaluate(()=>latest.doc.anchors.length),1);
  await content.focus();await page.keyboard.press("Control+Home");
  await page.keyboard.insertText("😀 ");
  assert.equal(await page.evaluate(()=>latest.doc.anchors[0].from),3);
  await content.focus();
  await page.keyboard.press("Control+Home");
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowRight");
  for(let i=0;i<3;i++)await page.keyboard.press("Shift+ArrowRight");
  await page.keyboard.type("__standing__");
  assert.equal(await page.evaluate(()=>latest.text.slice(latest.doc.anchors[0].from,latest.doc.anchors[0].to)),"__standing__");
  await page.keyboard.press("Control+Home");
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowRight");
  for(let i=0;i<12;i++)await page.keyboard.press("Shift+ArrowRight");
  await page.keyboard.press("Control+c");
  await page.keyboard.press("Control+End");
  await page.keyboard.press("Control+v");
  assert.equal(await page.evaluate(()=>latest.doc.anchors.length),2);
  const beforeTrial=await page.evaluate(()=>writes);
  await click("Solo / restore");
  assert.equal(await page.evaluate(()=>writes),beforeTrial);
  assert.equal(await page.evaluate(()=>node.__semanticTrial.include_inline),false);
  await click("Solo / restore");
  assert.equal(await page.evaluate(()=>node.__semanticTrial),null);
  assert.equal(await page.evaluate(()=>writes),beforeTrial);
  // The persisted line separator and offset remain unchanged after editing.
  await page.evaluate(async()=>{
    const d=structuredClone(latest.doc);
    d.anchors=[{id:"crlf",group:d.groups[0].id,mode:"selected",from:6,to:9}];
    await center.load("line\r\nred",d,"Saved");
  });
  await content.focus();await page.keyboard.press("Control+End");await page.keyboard.insertText("x");
  assert.equal(await page.evaluate(()=>latest.text),"line\r\nredx");
  assert.equal(await page.evaluate(()=>latest.text.slice(latest.doc.anchors[0].from,latest.doc.anchors[0].to)),"redx");
  const perf=await page.evaluate(async()=>{
    const {editor,unit}=await import("/editor.js");
    if(JSON.stringify(unit("red hair",3))!==JSON.stringify([0,3]) ||
       JSON.stringify(unit("red hair",1,6))!==JSON.stringify([0,8]))throw Error("Word boundary mapping failed");
    const parent=document.createElement("div");document.body.append(parent);
    const t="red __wave__ red ", group={name:"g",color:"#ffee44",enabled:true,id:"g",overrides:{}};
    const d={id:"x",encoder:{},groups:[group],anchors:[{group:"g",id:"a",from:4,to:12,mode:"selected"}]};
    let current;
    const cm=editor(parent,t,d,(text,doc)=>current={text,doc},()=>{});
    cm.insert(...unit(t,7),"__standing__");
    const replaced=current.doc.anchors[0];
    cm.undo();const restored=current.doc.anchors[0];cm.redo();
    cm.insert(4,16,"");const deleted=current.doc.anchors.length;
    cm.destroy();
    d.anchors=Array.from({length:500},(_,i)=>({...d.anchors[0],id:String(i),from:i*t.length,to:i*t.length+3}));
    const long=editor(parent,t.repeat(500),d,()=>{},()=>{});
    const start=performance.now();
    for(let i=0;i<50;i++)long.insert(0,0,"z");
    const elapsed=performance.now()-start;
    long.destroy();
    return {elapsed,replaced,restored,deleted};
  });
  assert.equal(perf.replaced.to,16);assert.equal(perf.restored.to,12);assert.equal(perf.deleted,0);
  assert.deepEqual(errors,[]);
  console.log("50 synchronous transactions, 500 annotations, 8500 UTF-16 units (ms)",perf.elapsed);
}finally{await browser.close();}
