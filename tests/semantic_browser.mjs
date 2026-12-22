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
    const library=window.presetLibrary={version:1,revision:0,presets:[]};
    api.fetchApi=async(path,options={})=>{
      if(!path.startsWith("/dora_dynamic_lora/group-presets"))return {json:async()=>schema};
      const body=options.body&&JSON.parse(options.body), id=path.split("/")[3];
      const preset=library.presets.find(p=>p.id===id);
      if(options.method)await window.holdPresetWrites;
      const reply=(data,status=200)=>({ok:status<400,status,json:async()=>structuredClone(data)});
      if(!options.method)return reply(library);
      if(options.method==="POST")library.presets.push({id:"p"+library.revision,revision:1,...body});
      else if(preset?.revision!==body.expected_revision)return reply({error:"Preset changed elsewhere."},409);
      else if(options.method==="DELETE")library.presets.splice(library.presets.indexOf(preset),1);
      else {const {expected_revision,...changes}=body;Object.assign(preset,changes,{revision:preset.revision+1});}
      library.revision++;
      return reply({...library,preset_id:options.method==="POST"?library.presets.at(-1).id:id});
    };
    const node={properties:{},outputs:[{links:[]},{links:[]},{links:[]}],addDOMWidget(n,t,root,options){
      root.style.width="640px";root.style.height="600px";document.body.append(root);window.layout=options;return {};
    }};
    const widget={type:"customtext",value:"red, __wave__, red"};
    const center=mount(node,widget,api,{change:(text,doc)=>{widget.value=text;window.latest={text,doc};window.writes=(window.writes||0)+1;},retry:()=>{}});
    window.center=center;window.node=node;window.widget=widget;
    await center.load(widget.value,null,"Local workflow");
  }, process.argv[2]?JSON.parse(await readFile(process.argv[2],"utf8")):fixture);
  const click=name=>page.getByRole("button",{name,exact:true}).click();
  assert.equal(await page.evaluate(()=>layout.getMaxHeight()),76);
  await click("Semantic mode");await page.getByRole("textbox",{name:"New group name"}).fill("identity");await click("+ Group");
  assert.equal(await page.evaluate(()=>layout.getMaxHeight()),undefined);
  assert.equal(await page.evaluate(()=>widget.hidden),true);
  assert.equal(await page.evaluate(()=>latest.doc.groups[0].name),"identity");
  assert.equal(await page.locator(".editor-page").isVisible(),true);
  assert.equal(await page.locator(".secondary-page").first().isVisible(),false);
  assert.equal(await page.locator(".group-table").isVisible(),true);
  await click("Settings");
  assert.equal(await page.locator(".editor-page").isVisible(),false);
  assert.equal(await page.getByText("Guidance defaults",{exact:true}).isVisible(),true);
  await click("Prompt");
  assert.equal(await page.locator(".prompt").isVisible(),true);
  assert.equal(await page.getByRole("button",{name:"identity · 0"}).isVisible(),true);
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
  // Click either word in a comma-delimited phrase: one anchor, one toggle.
  await page.evaluate(async()=>{
    const d=structuredClone(latest.doc);
    d.anchors=[];
    await center.load("portrait,  soft natural light , __wave__, soft natural light",d,"Saved");
  });
  await click("identity · 0");
  async function clickTextAt(offset) {
    const point=await content.evaluate((el,i)=>{
      const walker=document.createTreeWalker(el,NodeFilter.SHOW_TEXT);
      let node;
      while((node=walker.nextNode())) {
        if(i<node.length) {
          const range=document.createRange();range.setStart(node,i);range.setEnd(node,i+1);
          const rect=range.getBoundingClientRect();
          return {x:rect.x+rect.width/2,y:rect.y+rect.height/2};
        }
        i-=node.length;
      }
      throw Error("Text position not rendered");
    },offset);
    await page.mouse.click(point.x,point.y);
  }
  const phrase="soft natural light", template="portrait,  soft natural light , __wave__, soft natural light";
  const first=template.indexOf(phrase), last=template.lastIndexOf(phrase);
  const anchors=()=>page.evaluate(()=>latest.doc.anchors.map(a=>[a.from,a.to,latest.text.slice(a.from,a.to)]));
  await clickTextAt(first+2);
  await page.waitForFunction(()=>latest.doc.anchors.length===1 && latest.text.startsWith("portrait"));
  assert.deepEqual(await anchors(),[[first,first+phrase.length,phrase]]);
  await clickTextAt(first+phrase.length-2);
  await page.waitForFunction(()=>latest.doc.anchors.length===0);
  await clickTextAt(last+6);
  await page.waitForFunction(()=>latest.doc.anchors.length===1);
  assert.deepEqual(await anchors(),[[last,last+phrase.length,phrase]]);
  await clickTextAt(template.indexOf("__wave__")+3);
  await page.waitForFunction(()=>latest.doc.anchors.length===2);
  assert.deepEqual((await anchors())[1],[template.indexOf("__wave__"),template.indexOf("__wave__")+8,"__wave__"]);
  await click("Edit");
  await content.focus();
  await page.keyboard.press("Control+Home");
  for(let i=0;i<first;i++)await page.keyboard.press("ArrowRight");
  for(let i=0;i<4;i++)await page.keyboard.press("Shift+ArrowRight");
  await click("Assign selection");
  assert.deepEqual((await anchors())[2],[first,first+4,"soft"]);
  await page.evaluate(async()=>{
    const {assignmentSpan}=await import("/center.js");
    const cases=[
      ["  soft light  , red",4, [2,12]],
      ["portrait,  soft light  ,",16,[11,21]],
      ["portrait,  ",11,null],
      [",,",1,null],
      ["single phrase",13,[0,13]],
      ["😀 eyes, hair",3,[0,7]],
    ];
    for(const [text,point,expected] of cases)
      if(JSON.stringify(assignmentSpan(text,point))!==JSON.stringify(expected))
        throw Error("Unexpected phrase boundaries for "+JSON.stringify([text,point,expected,assignmentSpan(text,point)]));
  });
  // Exercise a realistic group count, with both primary editing surfaces visible.
  await page.evaluate(async()=>{
    const phrases=["character","standing","outfit","soft light","skin","eyes","fabric","sharp focus","natural colour"];
    const names=["identity","action","body","lighting","skin","facial_detail","texture","clarity","color"];
    const colors=["#76c9ff","#f6b95b","#92dd9e","#ed82ae","#b7a3ff","#61daca","#f8b5a0","#e8dc78","#91b7e8"];
    const text=phrases.join(", ")+", photography, realistic";
    const groups=names.map((name,i)=>({id:"g"+i,name,color:colors[i],enabled:true,overrides:{gain:4,stage:i<4?"planner_only":"refinement_only"}}));
    const anchors=phrases.map((phrase,i)=>({id:"a"+i,group:"g"+i,mode:"selected",from:text.indexOf(phrase),to:text.indexOf(phrase)+phrase.length}));
    await center.load(text,{version:1,id:"layout",groups,anchors,encoder:{},options:{mode:"selective_log_odds",gain:7}},"Saved");
  });
  assert.equal(await page.locator(".group-row:not(.group-head)").count(),9);
  assert.equal(await page.locator(".prompt").isVisible(),true);
  assert.equal(await page.locator(".secondary-page").first().isVisible(),false);
  assert.equal(await page.locator(".prompt").evaluate(el=>el.clientHeight>=178),true);
  assert.equal(await page.locator(".wildcard-bar").evaluate(el=>el.getBoundingClientRect().bottom<=el.closest(".dsm-semantic").getBoundingClientRect().bottom+1),true,"Wildcard controls must remain inside the default editor viewport");
  await page.getByRole("button",{name:"action · 1",exact:true}).click();
  assert.equal(await page.getByRole("button",{name:"Assign",exact:true}).getAttribute("aria-pressed"),"true");
  assert.match(await page.locator(".assignment-hint").textContent(),/action/);
  // Deselecting is UI-only; redraws and normal clicks must not reselect a group.
  const beforeToggle=await page.evaluate(()=>({writes,doc:structuredClone(node.__semantic)}));
  await click("action · 1");
  assert.equal(await page.locator(".group-row.active").count(),0);
  assert.equal(await page.locator(".group-select[aria-pressed=true]").count(),0);
  assert.equal(await page.getByRole("button",{name:"Edit",exact:true}).getAttribute("aria-pressed"),"true");
  assert.equal(await page.getByRole("button",{name:"Assign",exact:true}).isEnabled(),false);
  assert.deepEqual(await page.evaluate(()=>({writes,doc:node.__semantic})),beforeToggle);
  await clickTextAt(1);
  await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
  assert.deepEqual(await page.evaluate(()=>({writes,doc:node.__semantic})),beforeToggle);
  await content.focus();await page.keyboard.press("Control+End");await page.keyboard.insertText(", test");
  assert.equal(await page.evaluate(()=>latest.text.endsWith(", test")),true);
  assert.deepEqual(await page.evaluate(()=>latest.doc.anchors),beforeToggle.doc.anchors);
  assert.equal(await page.locator(".group-row.active").count(),0);
  await click("body · 1");
  assert.equal(await page.getByRole("button",{name:"Assign",exact:true}).getAttribute("aria-pressed"),"true");
  await click("action · 1");
  assert.equal(await page.locator(".group-select[aria-pressed=true]").textContent(),"action · 1");
  if(process.env.SEMANTIC_SCREENSHOT)await page.locator(".dsm-semantic").screenshot({path:process.env.SEMANTIC_SCREENSHOT});
  // A complete profile carries exact text, ranges and authoring settings.
  const source=await page.evaluate(async()=>{
    const text="😀 portrait\r\n__wave__, red";
    const document={version:1,id:"profile-source",groups:[
      {id:"identity",name:"identity",enabled:false,color:"#abcdef",overrides:{gain:4,stage:"planner_only"}},
      {id:"lighting",name:"lighting",enabled:true,color:"#123456",overrides:{strength:-1}}
    ],anchors:[
      {id:"selected",group:"identity",mode:"selected",from:text.indexOf("__wave__"),to:text.indexOf("__wave__")+8},
      {id:"dynamic",group:"lighting",mode:"all",phrase:"red"}
    ],encoder:{case_sensitive:false,counterfactual_groups:"identity"},options:{gain:2,stage_scope:"planner_only"},include_inline:false};
    await center.load(text,document,"Saved");
    node.properties.semantic_workflow={execution:"partitioned_spark"};
    return {text,document,writes};
  });
  const openProfiles=async()=>{await click("Settings");};
  const picker=page.getByRole("combobox",{name:"Saved profiles"});
  await openProfiles();
  assert.equal(await picker.locator("option").count(),1);
  assert.equal(await page.getByRole("button",{name:"Load profile",exact:true}).isEnabled(),false);
  assert.equal(await page.getByRole("button",{name:"Apply policy",exact:true}).isEnabled(),false);
  assert.equal(await page.getByRole("button",{name:"Update profile",exact:true}).isEnabled(),false);
  page.once("dialog",async dialog=>{assert.equal(dialog.type(),"prompt");await dialog.dismiss();});
  await click("Save as…");
  assert.equal(await picker.locator("option").count(),1);
  page.once("dialog",async dialog=>{assert.equal(dialog.type(),"prompt");await dialog.accept("  Portrait – soft light  ");});
  await click("Save as…");
  const key="$Portrait – soft light";
  assert.equal(await picker.inputValue(),key);
  assert.deepEqual(await page.evaluate(key=>node.properties.semantic_profiles[key],key),{version:2,text:source.text,document:source.document});
  assert.match(await page.locator(".message").textContent(),/Saved profile/);
  assert.equal(await page.evaluate(()=>writes),source.writes);
  const target=await page.evaluate(async()=>{
    // Simulate reopening the workflow properties, then selecting another preset.
    node.properties=JSON.parse(JSON.stringify(node.properties));
    const text="blue";
    const document={version:1,id:"profile-destination",groups:[
      {id:"other",name:"identity",enabled:true,color:"#fedcba",overrides:{gain:1}}
    ],anchors:[{id:"blue",group:"other",mode:"selected",from:0,to:4}],encoder:{},options:{},include_inline:true};
    await center.load(text,document,"Saved");
    return {text,document,writes};
  });
  await openProfiles();
  await picker.selectOption(key);
  // A second name must coexist with the first, and a cancelled update
  // must not replace the first snapshot.
  page.once("dialog",dialog=>dialog.accept("Alternative"));
  await click("Save as…");
  assert.equal(await picker.inputValue(),"$Alternative");
  assert.equal(await picker.locator("option").count(),3);
  await picker.selectOption(key);
  page.once("dialog",dialog=>dialog.dismiss());await click("Update profile");
  assert.deepEqual(await page.evaluate(key=>node.properties.semantic_profiles[key].document,key),source.document);
  await click("Apply policy");
  assert.equal(await page.evaluate(()=>widget.value),target.text);
  assert.deepEqual(await page.evaluate(()=>node.__semantic),target.document);
  assert.equal(await page.evaluate(()=>node.__semanticTrial.groups[0].overrides.gain),4);
  assert.equal(await page.evaluate(()=>writes),target.writes);
  // Cancelled replacement must retain the current prompt and trial.
  page.once("dialog",dialog=>dialog.dismiss());await click("Load profile");
  assert.equal(await page.evaluate(()=>widget.value),target.text);
  assert.equal(await page.evaluate(()=>node.__semanticTrial.groups[0].overrides.gain),4);
  assert.equal(await page.evaluate(()=>writes),target.writes);
  page.once("dialog",dialog=>dialog.accept());await click("Load profile");
  await page.waitForFunction(count=>writes===count+1,target.writes);
  assert.deepEqual(await page.evaluate(()=>latest),{text:source.text,doc:{...source.document,id:target.document.id}});
  assert.equal(await page.evaluate(()=>node.__semanticTrial),null);
  assert.deepEqual(await page.evaluate(()=>node.properties.semantic_workflow),{execution:"partitioned_spark"});
  assert.deepEqual(await page.evaluate(key=>node.properties.semantic_profiles[key].document,key),source.document);
  assert.equal(await page.locator(".group-row:not(.group-head)").count(),2);
  assert.deepEqual(await page.locator(".cm-line").allTextContents(),["😀 portrait","__wave__, red"]);
  // Legacy profiles continue to apply policy but cannot silently replace text.
  await page.evaluate(async()=>{
    node.properties.semantic_profiles.$B={groups:[{id:"identity",name:"identity",enabled:true,overrides:{gain:3}}],options:{gain:1},include_inline:true};
    await center.load(widget.value,node.__semantic,"Saved");
  });
  await openProfiles();
  await picker.selectOption("$B");
  assert.equal(await picker.locator('option[value="$B"]').textContent(),"B (policy only)");
  assert.equal(await page.getByRole("button",{name:"Load profile",exact:true}).isEnabled(),false);
  const legacyWrites=await page.evaluate(()=>writes);
  assert.equal(legacyWrites,target.writes+1);
  await click("Apply policy");
  assert.equal(await page.evaluate(()=>node.__semanticTrial.groups[0].overrides.gain),3);
  assert.equal(await page.evaluate(()=>widget.value),source.text);
  assert.equal(await page.evaluate(()=>writes),legacyWrites);
  // Updating an old policy creates a complete snapshot; deleting it leaves
  // the prompt and other named profiles intact.
  page.once("dialog",dialog=>dialog.accept());await click("Update profile");
  assert.equal(await page.evaluate(()=>node.properties.semantic_profiles.$B.version),2);
  assert.equal(await page.getByRole("button",{name:"Load profile",exact:true}).isEnabled(),true);
  page.once("dialog",dialog=>dialog.dismiss());await click("Delete profile");
  assert.equal(await picker.inputValue(),"$B");
  page.once("dialog",dialog=>dialog.accept());await click("Delete profile");
  assert.equal(await picker.inputValue(),"");
  assert.equal(await picker.locator("option").count(),3);
  assert.equal(await page.evaluate(()=>widget.value),source.text);
  assert.equal(await page.evaluate(()=>writes),legacyWrites);
  // Preset A (annotated) -> legacy B (no semantic_document) -> A. The
  // same editor and named profiles must remain available, with no draft
  // created by selection and no stale group or trial carried into B.
  const managerCode=(await readFile(new URL("../web/dora_state_manager.js",import.meta.url),"utf8")).replace(/^import .*$/gm,"");
  const beforeSwitch=await page.evaluate(code=>{
    const saved=structuredClone(node.__semantic);
    const text=widget.value;
    const calls=[];
    const app={registerExtension(){},graph:null};
    const api={async fetchApi(path,opts){calls.push({path,method:opts?.method||"GET"});return {ok:true,json:async()=>({})};}};
    // Use the real State Manager preset tile, updateState, owner resolution
    // and restoreBox; only the network and graph host are replaced.
    const h=Function("app","api","requestAnimationFrame","window",code+
      "\nreturn {stateLibraryClient,normalizeState,defaultUiState,restoreBox,renderPresetTile};")(app,api,()=>1,window);
    const state=h.normalizeState({version:3,characters:[{id:"c",name:"C",prompts:[
      {id:"a",name:"Annotated A",positive:text,text_boxes:[{role:"positive",slot:"default",text,semantic_document:saved}]},
      {id:"c",name:"Legacy C",positive:"second legacy prompt"}
    ]},{id:"other",name:"Other character",prompts:[
      {id:"b",name:"Legacy B",positive:"legacy prompt, __wave__"}
    ]}]});
    h.stateLibraryClient.state=structuredClone(state);
    h.stateLibraryClient.revision=10;
    h.stateLibraryClient.canonical=null;
    const w=(name,value)=>({name,value});
    const manager={id:1,type:"State Manager",comfyClass:"State Manager",properties:{},
      __dsm:{state:structuredClone(state),uiState:h.defaultUiState()},
      widgets:[w("selected_character_id","c"),w("selected_prompt_id","a")],
      outputs:[{name:"state_control",links:[10]}]};
    widget.name="text";
    Object.assign(node,{id:2,type:"State Manager Text Box",comfyClass:"State Manager Text Box",
      inputs:[{name:"state_control",link:10}],widgets:[w("role","positive"),w("state_slot","default"),widget],
      getInputNode:()=>manager,__center:center});
    node.outputs[1].links=[20];node.outputs[2].links=[21];
    app.graph={_nodes:[manager,node],getNodeById:id=>String(id)==="2"?node:manager,
      links:{10:{target_id:2,target_slot:0}}};
    node.graph=manager.graph=app.graph;
    h.restoreBox(node,manager,true);
    const list=document.createElement("div");
    document.body.append(list);
    for(const character of state.characters)
      for(const prompt of character.prompts)
        list.append(h.renderPresetTile(manager,character,prompt,"c","a"));
    window.switchHarness={h,manager,calls};
    return {saved,text,writes};
  },managerCode);
  await openProfiles();await picker.selectOption(key);await click("Apply policy");
  assert.notEqual(await page.evaluate(()=>node.__semanticTrial),null);
  await click("Legacy B");
  assert.equal(await page.locator(".editor-page").isVisible(),true);
  assert.equal(await page.locator(".group-row:not(.group-head)").count(),0);
  assert.deepEqual(await page.locator(".cm-line").allTextContents(),["legacy prompt, __wave__"]);
  assert.deepEqual(await page.evaluate(()=>({document:node.__semantic,trial:node.__semanticTrial,hidden:widget.hidden,writes,invalid:center.invalid()})),
    {document:null,trial:null,hidden:true,writes:beforeSwitch.writes,invalid:false});
  assert.equal(await page.evaluate(()=>layout.getMaxHeight()),undefined);
  await openProfiles();await picker.selectOption(key);
  assert.equal(await page.getByRole("button",{name:"Load profile",exact:true}).isEnabled(),true);
  assert.equal(await page.getByRole("button",{name:"Apply policy",exact:true}).isEnabled(),false);
  await click("Annotated A");
  assert.equal(await page.locator(".group-row:not(.group-head)").count(),2);
  assert.deepEqual(await page.evaluate(()=>node.__semantic),beforeSwitch.saved);
  assert.equal(await page.evaluate(()=>writes),beforeSwitch.writes);
  // Load a named profile straight into a legacy preset; the complete
  // prompt/document must go through the normal change callback exactly once.
  await click("Legacy C");
  assert.equal(await page.evaluate(()=>widget.value),"second legacy prompt");
  assert.equal(await page.evaluate(()=>switchHarness.calls.filter(c=>c.method!=="GET").length),0);
  assert.equal(await page.evaluate(()=>switchHarness.h.stateLibraryClient.revision),10);
  assert.equal(await page.evaluate(()=>switchHarness.h.stateLibraryClient.state.characters[1].prompts[0].text_boxes[0].semantic_document),undefined);
  await openProfiles();await picker.selectOption(key);
  page.once("dialog",dialog=>dialog.accept());await click("Load profile");
  assert.equal(await page.evaluate(()=>writes),beforeSwitch.writes+1);
  assert.equal(await page.evaluate(()=>widget.value),source.text);
  assert.deepEqual(await page.evaluate(()=>node.__semantic.groups),source.document.groups);
  assert.deepEqual(await page.evaluate(()=>node.__semantic.anchors),source.document.anchors);
  // Import legacy controls while the destination box already owns both semantic links.
  await page.evaluate(async()=>{
    await center.load("red, __wave__",null,"Saved");
    const enc={id:31,comfyClass:"Krea2SemanticTextEncode",widgets:[{name:"targets",value:"color: red"}],
      inputs:[{name:"wildcard_provenance",link:40},{name:"semantic_selection",link:41}]};
    const guide={id:32,comfyClass:"Krea2TokenGuidance",widgets:[{name:"gain",value:2}],
      inputs:[{name:"semantic_conditioning",link:42},{name:"semantic_policy",link:43}]};
    node.graph={_nodes:[node,enc,guide],links:{41:{origin_id:node.id,origin_slot:1},43:{origin_id:999,origin_slot:2}}};
    window.importGuide=guide;
  });
  const importWrites=await page.evaluate(()=>writes);
  await click("Import existing targets");
  assert.match(await page.locator(".message").textContent(),/semantic_policy is supplied by another source/);
  assert.equal(await page.evaluate(()=>writes),importWrites);
  await page.evaluate(()=>{node.graph.links[43].origin_id=node.id;importGuide.inputs.push({name:"gain",link:44,widget:{name:"gain"}});});
  await click("Import existing targets");
  assert.match(await page.locator(".message").textContent(),/gain is externally driven/);
  assert.equal(await page.evaluate(()=>writes),importWrites);
  await page.evaluate(()=>importGuide.inputs.pop());
  page.once("dialog",dialog=>dialog.accept());await click("Import existing targets");
  assert.equal(await page.evaluate(()=>writes),importWrites+1);
  assert.equal(await page.evaluate(()=>node.__semantic.groups[0].name),"color");
  assert.equal(await page.evaluate(()=>node.__semantic.options.gain),2);
  // Group presets: save, switch in place, remove, restore, undo and protect unsaved text.
  await page.evaluate(async()=>{
    const text="portrait, ARRI dark, low-key, soft light, red\r\nend";
    const at=(id,group,phrase)=>({id,group,mode:"selected",from:text.indexOf(phrase),to:text.indexOf(phrase)+phrase.length});
    await center.load(text,{version:1,id:"presets",groups:["camera","lighting"].map((name,i)=>
      ({id:name,name,color:["#ed82ae","#f6b95b"][i],enabled:true,overrides:{}})),
      anchors:[at("c1","camera","ARRI dark"),at("c2","camera","low-key"),at("l","lighting","soft light")],encoder:{},options:{}},"Saved");
    window.original=text;
  });
  const camera=page.getByRole("combobox",{name:"Preset for camera"});
  const shown=()=>camera.evaluate(el=>el.selectedOptions[0].textContent);
  const prompt=()=>page.evaluate(()=>latest.text);
  const covered=group=>page.evaluate(group=>node.__semantic.anchors.filter(a=>a.group===group)
    .map(a=>widget.value.slice(a.from,a.to)),group);
  const presetWrites=await page.evaluate(()=>writes);
  assert.equal(await shown(),"Custom text");
  // Unsaved group text needs confirmation. Cancelling changes nothing.
  page.once("dialog",d=>{assert.match(d.message(),/not saved as a preset/);d.dismiss();});
  await camera.selectOption({label:"None"});
  assert.equal(await shown(),"Custom text");
  assert.equal(await page.evaluate(()=>writes),presetWrites);
  page.once("dialog",d=>d.accept("Dark"));
  await camera.selectOption("save");
  await page.waitForFunction(()=>node.__semantic.groups[0].preset);
  assert.equal(await shown(),"Dark");
  assert.equal(await page.evaluate(()=>widget.value===original),true);
  // A new preset can be written without touching the prompt.
  await camera.selectOption("manage");
  const panel=page.locator("details",{has:page.getByText("Text presets · camera",{exact:true})});
  await panel.getByRole("textbox",{name:"New preset name"}).fill("Bright");
  await panel.getByRole("textbox",{name:"New preset text"}).fill("high-key 😀, EI 200");
  await panel.getByRole("button",{name:"Create preset"}).click();
  await page.waitForFunction(()=>presetLibrary.presets.length===2);
  assert.equal(await panel.getByRole("textbox",{name:"New preset text"}).inputValue(),"");
  assert.equal(await page.evaluate(()=>widget.value===original),true);
  await click("Prompt");
  const beforeSwitchWrites=await page.evaluate(()=>writes);
  await camera.selectOption({label:"Bright"});
  assert.equal(await prompt(),"portrait, high-key 😀, EI 200, soft light, red\r\nend");
  assert.deepEqual(await covered("camera"),["high-key 😀, EI 200"]);
  assert.deepEqual(await covered("lighting"),["soft light"]);
  assert.equal(await page.evaluate(()=>writes),beforeSwitchWrites+1);
  await camera.selectOption({label:"None"});
  assert.equal(await prompt(),"portrait, soft light, red\r\nend");
  assert.deepEqual(await covered("camera"),[]);
  assert.equal(await shown(),"None");
  // The vacant position follows edits, a reload and a line separator.
  await content.focus();await page.keyboard.press("Control+Home");await page.keyboard.insertText("a ");
  await page.evaluate(()=>center.load(latest.text,structuredClone(latest.doc),"Saved"));
  await camera.selectOption({label:"Dark"});
  assert.equal(await prompt(),"a "+await page.evaluate(()=>original));
  assert.deepEqual(await covered("camera"),["ARRI dark","low-key"]);
  assert.equal(await shown(),"Dark");
  // One switch is one undo step, for text, ranges and the selected preset.
  await camera.selectOption({label:"Bright"});await click("Undo");
  assert.deepEqual(await covered("camera"),["ARRI dark","low-key"]);
  assert.equal(await shown(),"Dark");
  await click("Redo");assert.equal(await shown(),"Bright");
  // Typing inside the preset marks it as edited, and Update stores the edit.
  await content.focus();await page.keyboard.press("Control+Home");
  for(let i=0;i<"a portrait, hi".length;i++)await page.keyboard.press("ArrowRight");
  await page.keyboard.insertText("X");
  assert.equal(await shown(),"Bright · edited");
  page.once("dialog",d=>d.dismiss());await camera.selectOption({label:"Dark"});
  assert.equal(await shown(),"Bright · edited");
  page.once("dialog",d=>d.accept());await camera.selectOption("update");
  await page.waitForFunction(()=>presetLibrary.presets[1].revision===2);
  await page.waitForFunction(()=>document.querySelector('[aria-label="Preset for camera"]').selectedOptions[0].textContent==="Bright");
  assert.equal(await page.evaluate(()=>presetLibrary.presets[1].fragments[0].text),"hiXgh-key 😀, EI 200");
  // A preset switch cannot leave counterfactual editing without its target.
  await page.evaluate(()=>center.load(widget.value,{...structuredClone(node.__semantic),
    encoder:{counterfactual:"remove",counterfactual_groups:"camera"}},"Saved"));
  const guarded=await page.evaluate(()=>writes);
  await camera.selectOption({label:"None"});
  assert.match(await page.locator(".message").first().textContent(),/Counterfactual editing needs/);
  assert.equal(await shown(),"Bright");
  assert.equal(await page.evaluate(()=>writes),guarded);
  // Emptying one of two counterfactual groups reports what remains.
  await page.evaluate(()=>{const doc=structuredClone(node.__semantic);doc.encoder.counterfactual_groups="camera,lighting";
    return center.load(widget.value,doc,"Saved");});
  await camera.selectOption({label:"None"});
  assert.match(await page.locator(".message").first().textContent(),/text only in lighting\./);
  await click("Undo");
  assert.equal(await shown(),"Bright");
  // A save that finishes after another switch must not relabel the newer text.
  await page.evaluate(()=>{window.holdPresetWrites=new Promise(r=>window.releasePresetWrites=r);});
  page.once("dialog",d=>d.accept("Late"));
  await camera.selectOption("save");
  await camera.selectOption({label:"Dark"});
  await page.evaluate(()=>{releasePresetWrites();window.holdPresetWrites=null;});
  await page.waitForFunction(()=>presetLibrary.presets.some(p=>p.name==="Late")&&
    [...document.querySelector('[aria-label="Preset for camera"]').options].some(o=>o.textContent==="Late"));
  assert.equal(await shown(),"Dark");
  assert.equal(await page.evaluate(()=>node.__semantic.groups[0].preset===presetLibrary.presets.find(p=>p.name==="Dark").id),true);
  // A partial overlap is refused without a write. A shared phrase reports its other group.
  const overlapped=await page.evaluate(async()=>{
    window.beforeOverlap={text:widget.value,doc:structuredClone(node.__semantic)};
    const doc=structuredClone(node.__semantic),first=doc.anchors.find(a=>a.group==="camera");
    doc.anchors.push({id:"cut",group:"lighting",mode:"selected",from:first.from-3,to:first.from+4});
    await center.load(widget.value,doc,"Saved");
    return {writes,text:widget.value,doc};
  });
  await camera.selectOption({label:"Bright"});
  assert.match(await page.locator(".message").first().textContent(),/partly overlaps the lighting assignment/);
  assert.deepEqual(await page.evaluate(()=>({writes,text:widget.value,doc:node.__semantic})),overlapped);
  assert.equal(await shown(),"Dark");
  await page.evaluate(()=>{
    const doc=structuredClone(beforeOverlap.doc),first=doc.anchors.find(a=>a.group==="camera");
    doc.anchors.push({...first,id:"shared",group:"lighting"});
    return center.load(beforeOverlap.text,doc,"Saved");
  });
  page.once("dialog",d=>d.accept());
  await camera.selectOption({label:"Bright"});
  assert.match(await page.locator(".message").first().textContent(),/also assigned to lighting/);
  // A writer without slot support may change the text and keep the slots.
  await camera.selectOption({label:"None"});
  const slots=await page.evaluate(()=>node.__semantic.slots.length);
  assert.ok(slots>0);
  await page.evaluate(()=>{const doc=structuredClone(node.__semantic);doc.anchors=[];return center.load("Zz"+widget.value.slice(2),doc,"Saved");});
  assert.match(await page.locator(".message").first().textContent(),/remembered positions .* were dropped/);
  await camera.selectOption({label:"Bright"});
  assert.equal(await page.evaluate(()=>widget.value.startsWith("Zz")&&widget.value.endsWith("end, hiXgh-key 😀, EI 200")),true);
  await page.evaluate(()=>center.load(beforeOverlap.text,beforeOverlap.doc,"Saved"));
  await camera.selectOption({label:"Bright"});
  // Library changes from elsewhere keep a rename and a new preset that are being typed.
  await camera.selectOption("manage");
  const rename=panel.getByRole("textbox",{name:"Preset name",exact:true}).first();
  assert.equal(await rename.inputValue(),"Bright");
  await panel.getByRole("textbox",{name:"New preset text"}).fill("draft");
  await rename.fill("Bright day");
  await rename.evaluate(el=>el.setSelectionRange(2,4));
  await page.evaluate(()=>{
    presetLibrary.presets.push({id:"remote",revision:1,group:"camera",name:"A remote",fragments:presetLibrary.presets[0].fragments});
    const bright=presetLibrary.presets.find(p=>p.name==="Bright");
    window.oldFragments=bright.fragments;
    bright.fragments=structuredClone(presetLibrary.presets[0].fragments);
    bright.revision++;
    presetLibrary.revision++;window.dispatchEvent(new Event("focus"));
  });
  await panel.locator(".preset-item").nth(4).waitFor();
  const typing=()=>page.evaluate(()=>{const e=document.activeElement;return [e.value,e.selectionStart,e.selectionEnd];});
  assert.deepEqual(await typing(),["Bright day",2,4]);
  assert.deepEqual(await panel.getByRole("textbox",{name:"Preset name",exact:true}).evaluateAll(x=>x.map(e=>e.value)),
    ["A remote","Bright day","Dark","Late"]);
  assert.equal(await panel.getByRole("textbox",{name:"New preset text"}).inputValue(),"draft");
  await page.keyboard.press("Enter");
  await page.waitForFunction(()=>presetLibrary.presets.some(p=>p.name==="Bright day"));
  assert.equal(await page.evaluate(()=>presetLibrary.presets.find(p=>p.name==="Bright day").fragments[0].text),"ARRI dark");
  await page.evaluate(()=>{const bright=presetLibrary.presets.find(p=>p.name==="Bright day");
    bright.name="Bright";bright.fragments=oldFragments;bright.revision++;
    presetLibrary.presets=presetLibrary.presets.filter(p=>!["A remote","Late"].includes(p.name));
    presetLibrary.revision++;window.dispatchEvent(new Event("focus"));});
  await panel.locator(".preset-item").nth(3).waitFor({state:"detached"});
  await click("Prompt");
  await page.evaluate(()=>{window.guardedWrites=writes;});
  // Presets of another group can be copied. Deleting one keeps the prompt.
  await page.getByRole("combobox",{name:"Preset for lighting"}).selectOption("manage");
  await click("Copy to lighting");
  await page.waitForFunction(()=>presetLibrary.presets.some(p=>p.group==="lighting"));
  await click("Prompt");await camera.selectOption("manage");
  page.once("dialog",d=>d.accept());
  await panel.locator(".preset-item").first().getByRole("button",{name:"Delete"}).click();
  await page.waitForFunction(()=>!presetLibrary.presets.some(p=>p.name==="Bright"&&p.group==="camera"));
  await click("Prompt");
  assert.equal(await shown(),"Custom text");
  assert.equal(await page.evaluate(()=>writes===guardedWrites),true);
  // Keyboard focus stays on the preset <select> across preset switches.
  await camera.focus();
  page.once("dialog",d=>d.accept());
  await camera.selectOption({label:"Dark"});
  assert.equal(await shown(),"Dark");
  assert.equal(await page.evaluate(()=>document.activeElement?.getAttribute("aria-label")),"Preset for camera");
  // Duplicate-text Save as links the newly created preset rather than staying on Dark.
  page.once("dialog",d=>d.accept("ZetaDark"));
  await camera.selectOption("save");
  await page.waitForFunction(()=>presetLibrary.presets.some(p=>p.name==="ZetaDark"));
  assert.equal(await shown(),"ZetaDark");
  // An explicit switch to identical text also supersedes a pending link.
  await page.evaluate(()=>{window.holdPresetWrites=new Promise(r=>window.releasePresetWrites=r);});
  page.once("dialog",d=>d.accept("ZetaLate"));
  await camera.selectOption("save");
  await camera.selectOption({label:"Dark"});
  await page.evaluate(()=>{releasePresetWrites();window.holdPresetWrites=null;});
  await camera.locator("option",{hasText:"ZetaLate"}).waitFor({state:"attached"});
  assert.equal(await shown(),"Dark");
  // An enclosing target is dormant during removal, including after reload.
  await page.evaluate(()=>center.load("X, ARRI dark, low-key, Y",{version:1,id:"multi",encoder:{},options:{},
    groups:["camera","lighting"].map(name=>({id:name,name,color:"#ed82ae",enabled:true,overrides:{}})),
    anchors:[{id:"a",group:"camera",mode:"selected",from:3,to:12},
             {id:"b",group:"camera",mode:"selected",from:14,to:21},
             {id:"l",group:"lighting",mode:"selected",from:3,to:21}]},"Saved"));
  await camera.selectOption({label:"None"});
  assert.equal(await prompt(),"X, Y");
  assert.deepEqual(await covered("lighting"),[]);
  await page.evaluate(()=>center.load(latest.text,structuredClone(latest.doc),"Saved"));
  await camera.selectOption({label:"Dark"});
  assert.deepEqual(await covered("lighting"),["ARRI dark, low-key"]);
  await click("Undo");assert.deepEqual(await covered("lighting"),[]);
  await click("Redo");assert.deepEqual(await covered("lighting"),["ARRI dark, low-key"]);
  assert.equal(await page.evaluate(()=>node.__semantic.anchors.find(a=>a.group==="lighting").id),"l");
  // Typing next to an emptied group slot must invalidate it rather than splitting a word.
  await page.evaluate(()=>center.load("portrait, ARRI",{version:1,id:"split",encoder:{},options:{},
    groups:[{id:"camera",name:"camera",color:"#ed82ae",enabled:true,overrides:{}}],
    anchors:[{id:"a1",group:"camera",mode:"selected",from:10,to:14}]},"Saved"));
  page.once("dialog",d=>d.accept());
  await camera.selectOption({label:"None"});
  await content.focus();await page.keyboard.press("Control+End");await page.keyboard.insertText("s");
  await camera.selectOption({label:"Dark"});
  assert.equal(await prompt(),"portraits, ARRI dark, low-key");
  // Concurrent rename while editing must surface 409 conflict instead of overwriting remote name.
  await camera.selectOption("manage");
  const darkRename=panel.getByRole("textbox",{name:"Preset name",exact:true}).first();
  await darkRename.fill("LocalRename");
  await page.evaluate(()=>{
    const p=presetLibrary.presets.find(x=>x.name==="Dark");
    p.name="RemoteRename";p.revision++;presetLibrary.revision++;
    window.dispatchEvent(new Event("focus"));
  });
  await page.waitForTimeout(50);
  await page.keyboard.press("Enter");
  await page.waitForFunction(()=>/changed elsewhere/.test(document.querySelector(".message")?.textContent||""));
  assert.equal(await page.evaluate(()=>presetLibrary.presets.some(p=>p.name==="RemoteRename")),true);
  await click("Prompt");
  // Dynamic phrase inside an emptied counterfactual group must reject the switch before execution.
  await page.evaluate(()=>{
    window.dycfBefore=writes;
    return center.load("portrait, ARRI dark",{version:1,id:"dycf",
      encoder:{counterfactual:"remove",counterfactual_groups:"camera,lighting"},options:{},
      groups:[{id:"camera",name:"camera",color:"#ed82ae",enabled:true,overrides:{}},
              {id:"lighting",name:"lighting",color:"#f6b95b",enabled:true,overrides:{}}],
      anchors:[{id:"c1",group:"camera",mode:"selected",from:10,to:19},
               {id:"l1",group:"lighting",mode:"all",phrase:"ARRI"}]},"Saved");
  });
  await camera.selectOption({label:"None"});
  assert.match(await page.locator(".message").first().textContent(),/Counterfactual editing needs/);
  assert.equal(await page.evaluate(()=>widget.value),"portrait, ARRI dark");
  assert.equal(await page.evaluate(()=>writes===dycfBefore),true);
  // A second valid selector cannot hide a missing dynamic phrase.
  await page.evaluate(()=>{
    const doc=structuredClone(node.__semantic);
    doc.encoder={};
    doc.anchors.push({id:"l2",group:"lighting",mode:"first",phrase:"portrait"});
    return center.load(widget.value,doc,"Saved");
  });
  await camera.selectOption({label:"None"});
  assert.match(await page.locator(".message").first().textContent(),/ARRI.*no longer match/);
  assert.equal(await page.evaluate(()=>writes===dycfBefore),true);
  // Unchanged wildcard output may supply a target absent from the template.
  await page.evaluate(()=>{
    const doc=structuredClone(node.__semantic);
    doc.anchors=[{id:"c",group:"camera",mode:"selected",from:23,to:27},
                 {id:"l",group:"lighting",mode:"all",phrase:"rain"}];
    return center.load("portrait, __weather__, ARRI",doc,"Saved");
  });
  page.once("dialog",d=>d.accept());
  await camera.selectOption({label:"None"});
  assert.equal(await prompt(),"portrait, __weather__");
  assert.match(await page.locator(".message").first().textContent(),/after wildcard expansion/);
  await page.evaluate(()=>{
    const doc=structuredClone(node.__semantic);
    doc.anchors.push({id:"w",group:"camera",mode:"selected",from:10,to:21});
    return center.load(widget.value,doc,"Saved");
  });
  await camera.selectOption({label:"None"});
  assert.match(await page.locator(".message").first().textContent(),/rain.*no longer match/);
  assert.equal(await page.evaluate(()=>widget.value),"portrait, __weather__");
  // Orphaned slots from a deleted group must heal on load rather than breaking the group UI.
  await page.evaluate(()=>center.load("portrait, soft light",{version:1,id:"orph",encoder:{},options:{},
    groups:[{id:"lighting",name:"lighting",color:"#f6b95b",enabled:true,overrides:{}}],
    anchors:[{id:"l1",group:"lighting",mode:"selected",from:10,to:20}],
    slots:[{group:"deleted_cam",from:8,before:", ",after:"",prev:"t",next:","}],slots_text:"stub"},"Saved"));
  assert.equal(await page.locator(".group-row:not(.group-head)").count(),1);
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
