import {editor,unit} from "./editor.js";
import {captureGroup,groupPresetClient,presetState,resolvesPhrase,signature,swapGroup,textStamp,wildcardReferences} from "./group_presets.js";

const uid = () => crypto.randomUUID?.()??crypto.getRandomValues(new Uint32Array(4)).join("-");
const colors = ["#76c9ff","#f6b95b","#92dd9e","#ed82ae","#b7a3ff","#61daca"];
const runtime = new Set(["execution","partition_chunk_mb","diagnostics","provenance","selective_route"]);
const excluded = new Set(["text","targets","groups","group_overrides","group_gains","group_strengths","group_coefficients"]);
const types = ["Krea2SemanticTextEncode","Krea2TokenGuidance"];
const palette = i => ({id:uid(),name:"group"+(i+1),enabled:true,color:colors[i%colors.length],overrides:{}});
const clone = v => JSON.parse(JSON.stringify(v));
const lines = text => String(text || "").split(/\r?\n/).map(x=>x.trim()).filter(x=>x && !x.startsWith("#"));
const validName = /^[a-zA-Z0-9_-]+$/;
const fields = schema => Object.fromEntries(Object.entries({...schema.required,...schema.optional})
  .filter(([name,[type]])=>!excluded.has(name) && (Array.isArray(type)||["STRING","BOOLEAN","FLOAT","INT"].includes(type))));
const defaults = schema => Object.fromEntries(Object.entries(schema).map(([k,[type,info]])=>[k,info?.default??type[0]]));
const values = node => Object.fromEntries((node.widgets||[]).map(w=>[w.name,w.value]));

const overrideRanges={gain:[2**-8,2**8],strength:[-8,8],coefficient:[-8,8],sigma_start:[0,1],sigma_end:[0,1]};
const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const effective=(schema,options)=>({...defaults(schema),...options});
const sparse=(schema,options)=>Object.fromEntries(Object.entries(options)
  .filter(([key,value])=>!(key in schema)||!equal(value,defaults(schema)[key])));

function validate(doc,text) {
  if (!doc || doc.version!==1 || typeof doc.id!=="string" || !doc.id ||
      !Array.isArray(doc.groups) || !Array.isArray(doc.anchors) ||
      !doc.encoder || typeof doc.encoder!=="object" || Array.isArray(doc.encoder) ||
      !doc.options || typeof doc.options!=="object" || Array.isArray(doc.options))
    throw Error("Unsupported document. Update the semantic editor.");
  const names=new Set(),ids=new Set(),anchors=new Set();
  for (const g of doc.groups) {
    if (!g || typeof g.id!=="string" || !g.id || ids.has(g.id) ||
        typeof g.name!=="string" || !validName.test(g.name) || names.has(g.name) ||
        !/^#[a-fA-F0-9]{6}$/.test(g.color) || typeof g.enabled!=="boolean" ||
        !g.overrides || typeof g.overrides!=="object" || Array.isArray(g.overrides))
      throw Error("Invalid semantic group. Use unique names and identities.");
    if(g.preset!==undefined&&typeof g.preset!=="string")throw Error(g.name+": invalid preset reference.");
    names.add(g.name);ids.add(g.id);
    for(const [key,value] of Object.entries(g.overrides)) {
      if(key in overrideRanges) {
        const [min,max]=overrideRanges[key];
        if(typeof value!=="number"||!Number.isFinite(value)||value<min||value>max)
          throw Error(g.name+": "+key+" must be between "+min+" and "+max+".");
      } else if(!["stage","schedule","blocks"].includes(key)||typeof value!=="string"||!value||/\s/.test(value))
        throw Error(g.name+": invalid "+key+" override (no spaces).");
    }
    if("gain" in g.overrides && "strength" in g.overrides)throw Error(g.name+": choose gain or strength.");
    const start=g.overrides.sigma_start??doc.options.sigma_start??1;
    const end=g.overrides.sigma_end??doc.options.sigma_end??0;
    if(!(end<start))throw Error(g.name+": sigma end must be below sigma start.");
  }
  if(doc.include_inline!==undefined&&typeof doc.include_inline!=="boolean")throw Error("Invalid inline selection flag.");
  for(const a of doc.anchors) {
    if(!a||typeof a.id!=="string"||!a.id||anchors.has(a.id)||!ids.has(a.group)||!["selected","first","all"].includes(a.mode))
      throw Error("Invalid semantic annotation or unknown group.");
    anchors.add(a.id);
    if("phrase" in a) {
      if(a.mode==="selected"||"from" in a||"to" in a||typeof a.phrase!=="string"||!a.phrase.trim())
        throw Error("Invalid dynamic semantic phrase.");
    } else if(text!==undefined) {
      const boundary=i=>Number.isInteger(i)&&i>=0&&i<=text.length&&
        !(i>0&&i<text.length&&/[\uD800-\uDBFF]/.test(text[i-1])&&/[\uDC00-\uDFFF]/.test(text[i]));
      if(!boundary(a.from)||!boundary(a.to)||a.from>=a.to||!text.slice(a.from,a.to).trim())
        throw Error("Invalid UTF-16 annotation boundary.");
    }
  }
}

// CodeMirror edits LF coordinates. Preserve a uniform original line separator
// in the persisted text and translate every anchored range in both directions.
export function editorCoordinates(text,doc) {
  const separators=new Set(text.match(/\r\n|\r|\n/g)||[]);
  if(separators.size>1)throw Error("Mixed line endings. Normalize explicitly before semantic editing.");
  const separator=separators.values().next().value||"\n";
  const normalized=text.replace(/\r\n?/g,"\n");
  const map=new Map([[0,0]]);
  for(let i=0,j=0;i<text.length;) {
    i+=text.startsWith("\r\n",i)?2:1;
    map.set(i,++j);
  }
  const internal=clone(doc);
  for(const a of internal.anchors)if(!("phrase" in a)) {
    if(!map.has(a.from)||!map.has(a.to))throw Error("Annotation splits a line separator.");
    a.from=map.get(a.from);a.to=map.get(a.to);
  }
  // Vacant positions are only valid for the text they were saved with. Guessing
  // a new place could split a phrase, so stale positions are dropped together.
  let staleSlots=false;
  // Normalize only the working copy. The acknowledged document must stay
  // byte-for-byte comparable with the queued State Manager snapshot.
  if(internal.slots!==undefined) {
    const groups=new Set(internal.groups.map(g=>g.id));
    const active=new Set(internal.anchors.map(a=>a.id));
    const slots=internal.slots;
    internal.slots=Array.isArray(slots)?slots.filter(s=>s&&groups.has(s.group)&&!("to" in s)&&
      Number.isInteger(s.from)&&s.from>=0&&!/[\uD800-\uDBFF]/.test(text[s.from-1]||"")&&
      ["before","after","prev","next"].every(k=>typeof s[k]==="string")&&
      [s.before,s.after].every(v=>/^[ \t]*,?[ \t]*$/.test(v))&&
      [s.within,s.across].every(v=>v===undefined||Array.isArray(v)&&v.every(x=>typeof x==="string"))):[];
    staleSlots=!Array.isArray(slots)||internal.slots.length!==slots.length;
    for(const slot of internal.slots)if(slot.dormant!==undefined) {
      const dormant=slot.dormant;
      slot.dormant=Array.isArray(dormant)?dormant.filter(a=>a&&typeof a.id==="string"&&a.id&&
        slot.within?.includes(a.id)&&!active.has(a.id)&&groups.has(a.group)&&
        ["selected","first","all"].includes(a.mode)):[];
      if(!Array.isArray(dormant)||slot.dormant.length!==dormant.length)staleSlots=true;
    }
    if(internal.slots_text===textStamp(text)&&internal.slots.every(s=>map.has(s.from)))
      for(const s of internal.slots)s.from=map.get(s.from);
    else {staleSlots||=internal.slots.length>0;delete internal.slots;}
  }
  delete internal.slots_text;
  return {text:normalized,doc:internal,separator,staleSlots};
}
export function persistedCoordinates(text,doc,separator) {
  const result=clone(doc);
  if(separator.length!==1) {
    const offsets=new Uint32Array(text.length+1);
    for(let i=0;i<text.length;i++)offsets[i+1]=offsets[i]+(text[i]==="\n"?separator.length:1);
    for(const a of result.anchors)if(!("phrase" in a)){a.from=offsets[a.from];a.to=offsets[a.to];}
    for(const s of result.slots||[])s.from=offsets[s.from];
  }
  const persisted=text.replaceAll("\n",separator);
  if(result.slots?.length)result.slots_text=textStamp(persisted);
  else delete result.slots;
  return {text:persisted,doc:result};
}
const selectionPart=d=>({id:d.id,version:d.version,anchors:d.anchors,encoder:d.encoder,
  groups:d.groups.map(({id,name,color})=>({id,name,color}))});
const policyPart=d=>({groups:d.groups.map(({id,enabled,overrides})=>({id,enabled,overrides})),
  options:d.options,include_inline:d.include_inline??true});

// Legacy references without a unique authoring anchor stay dynamic until explicitly reassigned.
export function migrate(doc,text,enc,guide) {
  const d=clone(doc);
  const filter=String(guide.groups||"").split(",").map(x=>x.trim()).filter(Boolean);
  for (const [k,v] of Object.entries(enc)) if (k in d.encoder) d.encoder[k]=v;
  for (const [k,v] of Object.entries(guide)) if (k in d.options) d.options[k]=v;
  d.include_inline=!filter.length;
  for (const line of lines(enc.targets)) {
    const m=line.match(/^([\w-]+)\s*:(.*)$/);
    const g=palette(d.groups.length);
    if (m) g.name=m[1];
    g.enabled=!filter.length || filter.includes(g.name);
    d.groups.push(g);
    for (const phrase of new Set((m?m[2]:line).split("|").map(x=>x.trim()))) {
      if (!phrase) throw Error("Empty legacy phrase");
      const a={id:uid(),group:g.id,mode:d.encoder.occurrences};
      const index=text.indexOf(phrase);
      if (index>=0 && text.indexOf(phrase,index+1)<0) Object.assign(a,{from:index,to:index+phrase.length});
      else a.phrase=phrase;
      d.anchors.push(a);
    }
  }
  validate(d,text);
  function lookup(name) {
    const group=d.groups.find(g=>g.name===name.trim());
    if (!group) throw Error("Unmapped filter or inline override: "+name+". Original configuration retained.");
    return group.overrides;
  }
  filter.forEach(lookup);
  function set(name,pair) {
    const dst=lookup(name), [k,v,...extra]=pair.split("=");
    if (!v || extra.length || !["gain","strength","coefficient","stage","sigma_start","sigma_end","schedule","blocks"].includes(k)
        || k in dst || (["gain","strength"].includes(k) && ("strength" in dst || "gain" in dst))) throw Error("Review legacy override "+pair);
    dst[k]=["stage","schedule","blocks"].includes(k)?v:Number(v);
    if (Number.isNaN(dst[k])) throw Error("Invalid number "+v);
  }
  for (const [key,kind] of [["group_gains","gain"],["group_strengths","strength"],["group_coefficients","coefficient"]]) {
    for (const pair of lines(String(guide[key]||"").replaceAll(",","\n"))) {
      const [name,v]=pair.split("=");
      if (!v) throw Error("Invalid legacy value "+pair);
      set(name,kind+"="+v.trim());
    }
  }
  for (const line of lines(guide.group_overrides)) {
    const split=line.indexOf(":");
    if (split<0) throw Error("Invalid group override");
    for (const pair of line.slice(split+1).trim().split(/\s+/)) set(line.slice(0,split),pair);
  }
  validate(d,text);
  return d;
}

function syntax(d,text) {
  const entries=d.groups.map(g=>[g.name,d.anchors.filter(a=>a.group===g.id)
    .map(a=>(a.phrase??text.slice(a.from,a.to))+" ["+a.mode+(a.phrase?" · dynamic":"")+"]")]);
  const overrides=d.groups.map(g=>g.name+": "+Object.entries(g.overrides).map(([k,v])=>k+"="+v).join(" "));
  return entries.map(([name,t])=>name+": "+t.join(" | ")).join("\n")+"\n\n"+overrides.join("\n");
}

function element(tag,parent,label,props={}) {
  const el=document.createElement(tag);
  if (label!=null) el.textContent=label;
  Object.assign(el,props);
  parent.append(el);
  return el;
}

// A caret assignment addresses the comma-delimited prompt phrase, not
// an individual word. Explicit ranges still use the editor's range selection.
export function assignmentSpan(text, from, to = from) {
  if (from !== to) return unit(text, from, to);
  if (!Number.isInteger(from) || from < 0 || from > text.length) return null;
  const start = from === 0 ? 0 : text.lastIndexOf(",", from - 1) + 1;
  const comma = text.indexOf(",", from);
  const end = comma < 0 ? text.length : comma;
  const part = text.slice(start, end);
  const phrase = part.trim();
  if (!phrase) return null;
  const left = start + part.length - part.trimStart().length;
  return [left, left + phrase.length];
}

export function mount(node,widget,api,actions) {
  const root=document.createElement("div");
  root.className="dsm-semantic";
  element("style",root,`
.dsm-semantic{height:100%;overflow:auto;display:flex;flex-direction:column;gap:7px;background:var(--comfy-menu-bg,#25262a);color:var(--input-text,#eee);font:13px system-ui;padding:8px;box-sizing:border-box}
.dsm-semantic *{box-sizing:border-box}
.dsm-semantic [hidden]{display:none!important}
.dsm-semantic :is(button,input,select){background:var(--comfy-input-bg,#36383b);color:inherit;border:1px solid #8885;border-radius:5px;padding:5px 7px;min-width:0;font:inherit}
.dsm-semantic :is(button,summary){cursor:pointer}
.dsm-semantic button:hover{border-color:var(--input-text,#aaa)}
.dsm-semantic button.active,.dsm-semantic button[aria-pressed=true]{background:#69baff22;border-color:#69baff}
.dsm-semantic details{border-top:1px solid #8884;padding:7px 0}
.dsm-semantic summary{font-weight:600;padding:3px 0}
.dsm-semantic .row{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:3px 0}
.dsm-semantic .topbar{justify-content:space-between;margin:0}
.dsm-semantic .tabs{display:flex;gap:4px;border-bottom:1px solid #8884;padding-bottom:6px;flex-shrink:0}
.dsm-semantic .tabs button{border-color:transparent;background:transparent;flex:1}
.dsm-semantic .tabs button[aria-pressed=true]{background:#69baff22;border-color:#69baff}
.dsm-semantic .center-main{flex:1;min-height:0;display:flex;flex-direction:column;gap:7px}
.dsm-semantic .editor-page{display:flex;flex:1;flex-direction:column;min-height:0;gap:6px}
.dsm-semantic .secondary-page{flex:1;min-height:0;overflow:auto;padding-right:3px}
.dsm-semantic .groups-title{font-size:14px;font-weight:650;flex:1}
.dsm-semantic .group-area{display:flex;flex-direction:column;flex:0 1 auto;min-height:84px;max-height:50%;gap:3px}
.dsm-semantic .group-area>.row{flex-shrink:0;margin:0}
.dsm-semantic .group-table{flex:1 1 auto;min-height:0;max-height:264px;overflow:auto;border:1px solid #8884;border-radius:6px}
.dsm-semantic .group-row{display:grid;grid-template-columns:20px 22px minmax(68px,1fr) minmax(92px,1fr) 78px minmax(94px,.7fr);gap:5px;align-items:center;padding:1px 5px;border-bottom:1px solid #8882;font-size:12px}
.dsm-semantic .group-row:last-child{border-bottom:0}
.dsm-semantic .group-row.active{background:#69baff13;box-shadow:inset 3px 0 var(--group-color,#69baff)}
.dsm-semantic .group-row input,.dsm-semantic .group-row select,.dsm-semantic .group-select{width:100%;max-width:none;height:23px;padding:2px 5px}
.dsm-semantic .group-row input[type=checkbox]{width:14px;height:14px;margin:auto}
.dsm-semantic .group-row input[type=color]{width:21px;height:21px;padding:1px;cursor:pointer}
.dsm-semantic .group-head{font-size:11px;color:var(--descrip-text,#aeb3ba);font-weight:600;position:sticky;top:0;background:var(--comfy-menu-bg,#25262a);z-index:1;padding-top:3px;padding-bottom:3px}
.dsm-semantic .group-select{text-align:left;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;cursor:pointer;background:transparent}
.dsm-semantic .preset-select{text-overflow:ellipsis}
.dsm-semantic .preset-select.custom{color:var(--descrip-text,#aeb3ba)}
.dsm-semantic .preset-select.edited{color:#e6be78}
.dsm-semantic .preset-item{border-bottom:1px solid #8882;padding:5px 0}
.dsm-semantic .preset-item .row input{flex:1}
.dsm-semantic .preset-text{font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere;max-height:64px;overflow:auto;color:var(--descrip-text,#aeb3ba);user-select:text}
.dsm-semantic textarea{display:block;width:100%;min-height:64px;resize:vertical;background:var(--comfy-input-bg,#36383b);color:inherit;border:1px solid #8885;border-radius:5px;padding:5px 7px;font:inherit}
.dsm-semantic .assignment-bar,.dsm-semantic .wildcard-bar{flex-shrink:0;margin:0;padding:0}
.dsm-semantic .assignment-hint{font-size:12px;color:var(--descrip-text,#aeb3ba);min-height:16px;flex-shrink:0}
.dsm-semantic .prompt{flex:1 1 220px;min-height:180px;overflow:auto;border:1px solid #8885;border-radius:6px;background:var(--comfy-input-bg,#18191b)}
.dsm-semantic .wildcard-bar input{flex:1;max-width:none}
.dsm-semantic label{display:inline-flex;align-items:center;gap:5px;margin:3px 0}
.dsm-semantic input[type=number]{width:78px}
.dsm-semantic .settings-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:7px 12px;margin:8px 0}
.dsm-semantic .settings-grid label{display:flex;flex-direction:column;align-items:stretch;gap:4px;font-size:12px}
.dsm-semantic .settings-grid input:not([type=checkbox]),.dsm-semantic .settings-grid select{width:100%}
.dsm-semantic .settings-grid input[type=checkbox]{align-self:flex-start}
.dsm-semantic pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:300px;overflow:auto;user-select:text}
.dsm-semantic :disabled{opacity:.45}.dsm-semantic .status{color:#e6be78;font-size:12px}
.dsm-semantic .message:empty{display:none}
.dsm-semantic .message{font-size:12px;color:#e6be78;overflow-wrap:anywhere}
.dsm-semantic .menu{position:relative;margin:0;border:0;padding:0}
.dsm-semantic .menu>div{display:flex;flex-direction:column;gap:4px;padding:6px 0}
.dsm-semantic .menu:not([open])>div{display:none}
.dsm-semantic .menu summary{font-size:12px;font-weight:400}
.dsm-semantic .menu.needs-attention summary{color:#e6be78;font-weight:600}

`);
  for (const event of ["keydown","pointerdown","wheel"]) root.addEventListener(event,e=>e.stopPropagation());
  const semanticLinked=()=>!!node.outputs?.slice(1,3).some(output=>output.links?.length);
  let editorActive=false;
  const dom=node.addDOMWidget("semantic_snapshot","SEMANTIC_CENTER",root,{serialize:true,
    getMinHeight:()=>editorActive?320:76,getMaxHeight:()=>editorActive?undefined:76,
    getHeight:()=>editorActive?"100%":76});
  dom.serialize=false;
  dom.serializeValue=()=>{
    if(!node.__semantic&&!semanticLinked())return undefined;
    const managed=node.inputs?.some(i=>i.name==="state_control"&&i.link!=null);
    const snapshot=actions.snapshot?.() || {};
    return JSON.stringify({...snapshot,document:managed?undefined:node.__semantic??null,
      workflow:node.properties.semantic_workflow||{},trial_policy:node.__semanticTrial||undefined});
  };
  const row=p=>element("div",p,null,{className:"row"});
  const header=row(root);header.classList.add("topbar");
  const status=element("span",header,"Local workflow",{className:"status",role:"status"});
  const primaryActions=row(header);
  const menu=element("details",header,null,{className:"menu"});
  element("summary",menu,"Options");
  const menuItems=element("div",menu);
  const message=element("div",root,null,{className:"message",role:"alert"}), main=element("div",root,null,{className:"center-main"});
  const show=s=>{status.textContent=s;menu.classList.toggle("needs-attention",/fail|conflict|unsaved/i.test(s));};
  const error=e=>message.textContent=e.message||String(e);
  const safe=fn=>async e=>{try{message.textContent="";await fn(e);}catch(ex){error(ex);}};
  const button=(p,label,fn,title=label)=>element("button",p,label,{type:"button",title,onclick:safe(fn)});
  function section(p,label,open=false) {
    const s=element("details",p,null,{open});
    element("summary",s,label);
    return element("div",s);
  }
  function select(p,items,value,fn,label=x=>x) {
    const el=element("select",p);
    for (const x of items) element("option",el,label(x),{value:x});
    el.value=value;
    el.onchange=safe(()=>fn(el.value));
    return el;
  }
  function input(p,type,value,fn,props={}) {
    const el=element("input",p,null,{type,...props});
    if (type==="checkbox") el.checked=value;
    else el.value=value??"";
    el.onchange=safe(async()=>{
      if(type==="number"&&el.value!==""&&(!el.checkValidity()||!Number.isFinite(el.valueAsNumber))) {
        el.value=value??"";throw Error("Value outside the supported numeric range.");
      }
      try { await fn(type==="checkbox"?el.checked:type==="number"&&el.value!==""?el.valueAsNumber:el.value); }
      catch(e){if(type==="checkbox")el.checked=value;else el.value=value??"";throw e;}
    });
    return el;
  }
  let doc,text,cm,active,assigning=false,mode="selected",schema,invalid=false,serial=0;
  let separator="\n",rawText="",rawDoc=null,trial=null,trialKind=null,previousTrial=null;
  let trialLabel,trialControls,assignmentHint,groupHeading,showPage,editModeButton;
  const library=groupPresetClient(api);
  let presetPanel, presetView, presetRows=new Map(), groupButtons=new Map(), presetDraft={name:"",text:""};
  let drawAdvanced=()=>{};
  let table,advanced,global,report,preview,inspector,modeButton,assignSelectionButton,resolved;
  let revision=0, latestJob=null, profileKey="", refreshProfileAvailability=null, switchingPreset=false;
  const jobs=new Map();
  const originalType=widget.type;
  const workflow=()=>node.properties.semantic_workflow??={};
  const displayed=()=>trial||doc;
  const get=()=>displayed().groups.find(g=>g.id===active);
  const groupShape=groups=>groups.map(({preset:_,...rest})=>rest);
  const change=fn=>{
    const d=clone(displayed());fn(d,d.groups.find(g=>g.id===active));validate(d,text);
    if(trial) {
      if(!equal(selectionPart(doc),selectionPart(d)))throw Error("Commit or discard the policy trial before editing targets, names or colours.");
      setTrial(d,trialKind);
    } else cm.set(d);
  };
  const redraw=()=>{drawGroups();drawGlobal();};
  function setTrial(value,kind=null) {
    trial=value;trialKind=kind;
    node.__semanticTrial=value?policyPart(value):null;
    if(trialLabel)trialLabel.textContent=value?"Trial · not saved to preset":"";
    if(trialControls)trialControls.hidden=!value;
    stale();redraw();
    if(preview?.parentElement.open)preview.textContent=syntax(displayed(),text);
  }
  function commitTrial() {
    if(!trial)return;
    const next=trial;trial=null;trialKind=null;previousTrial=null;node.__semanticTrial=null;
    if(trialLabel)trialLabel.textContent="";
    if(trialControls)trialControls.hidden=true;
    cm.set(next);
  }
  function stale() {revision++; if (inspector) inspector.textContent="Previous execution · stale or unverified";}
  function update(str,d) {
    const previous=doc;
    const wasTextOnly=!rawDoc;
    const hadTrial=!!trial;
    if(hadTrial) {
      trial=null;trialKind=null;previousTrial=null;node.__semanticTrial=null;
      if(trialLabel)trialLabel.textContent="";
    if(trialControls)trialControls.hidden=true;
      message.textContent="Policy trial discarded because the prompt or annotations changed.";
    }
    text=str;doc=d;
    const saved=persistedCoordinates(str,d,separator);
    rawText=saved.text;rawDoc=saved.doc;node.__semantic=rawDoc;
    actions.change(rawText,rawDoc);
    refreshProfileAvailability?.();
    stale();
    if(!wasTextOnly&&!hadTrial&&!switchingPreset&&previous.groups.length===d.groups.length&&
        (previous.slots?.length??0)>(d.slots?.length??0)) {
      const lost=previous.slots.filter(s=>!(d.slots||[]).some(n=>n.group===s.group))
        .map(s=>d.groups.find(g=>g.id===s.group)?.name).filter(Boolean);
      if(lost.length)message.textContent="The prompt changed around the remembered position of "+
        [...new Set(lost)].join(", ")+". It was dropped; the next preset is added at the end.";
    }
    const structuralGroups=!wasTextOnly&&(!equal(groupShape(previous.groups),groupShape(d.groups)));
    if (wasTextOnly || hadTrial || structuralGroups || previous.options!==d.options) redraw();
    else {
      for(const [id,btn] of groupButtons) {
        const g=documentGroup(id);
        if(!g)continue;
        const count=d.anchors.filter(a=>a.group===g.id).length;
        btn.textContent=g.name+" · "+count;
        btn.title=(g.id===active?"Deselect "+g.name+" and return to Edit mode":"Assign to "+g.name+" · "+count+" targets");
      }
      if(advanced.parentElement.open) {
        if(previous.anchors.length!==d.anchors.length||
            !equal(previous.anchors.map(a=>[a.id,a.phrase??"",a.mode]),
                   d.anchors.map(a=>[a.id,a.phrase??"",a.mode]))) drawAdvanced();
        else for(const label of advanced.querySelectorAll("[data-anchor-id]")) {
          const a=d.anchors.find(x=>x.id===label.dataset.anchorId);
          if(a)label.textContent=a.phrase??text.slice(a.from,a.to);
        }
      }
    }
    if (preview.parentElement.open) preview.textContent=syntax(displayed(),text);
    syncPresets();
    if(cm&&!structuralGroups)drawPresetPanel();
  }
  const documentGroup=id=>doc.groups.find(g=>g.id===id);
  function syncPresets() {
    for(const [id,row] of presetRows) {
      const g=documentGroup(id);
      if(g)drawPresetSelect(row,g);
    }
  }
  function drawPresetSelect(el,g) {
    const state=presetState(text,doc,g,library.presets), {own,current,active,edited}=state;
    const linked=active??edited;
    const items=[];
    if(edited)items.push(["current",edited.name+" · edited"]);
    else if(current.length&&!active)items.push(["current","Custom text"]);
    items.push(["none","None"]);
    for(const p of linked&&!own.includes(linked)?[linked,...own]:own) {
      const tag=p.group!==g.name?" ("+p.group+")":(p.name==="None"||p.name==="Custom text")?" (preset)":"";
      items.push(["preset:"+p.id,p.name+tag]);
    }
    const actions=[];
    if(current.length)actions.push(["save","Save as new preset…"]);
    if(edited)actions.push(["update","Update “"+edited.name+"”"]);
    actions.push(["manage","Manage presets…"]);
    const value=active?"preset:"+active.id:current.length?"current":"none";
    const key=JSON.stringify([items,actions,value,library.error]);
    if(el.dataset.key===key){el.value=value;return state;}
    el.dataset.key=key;el.replaceChildren();
    for(const [v,label] of items)element("option",el,label,{value:v});
    const more=element("optgroup",el,null,{label:"Actions"});
    for(const [v,label] of actions)element("option",more,label,{value:v,disabled:!!library.error&&v!=="manage"});
    el.value=value;
    el.classList.toggle("edited",!!edited);
    el.classList.toggle("custom",!active&&!edited);
    el.title=(library.error||(edited?"The text differs from preset “"+edited.name+"”.":
      active?"Preset “"+active.name+"”":current.length?"This text is not saved as a preset.":"This group has no text in the prompt."))+" Gain and stage are not part of a text preset.";
    return state;
  }
  function loadPreset(id,preset) {
    const g=documentGroup(id), state=presetState(text,doc,g,library.presets);
    const result=swapGroup(text,doc,id,preset?.fragments??[],preset?.id);
    const d=result.doc;
    // Use the persisted line separator for matching and LF for editor offsets.
    const raw=value=>separator==="\n"?value:value.replaceAll("\n",separator);
    const resolved=(t,a)=>{
      if(a.mode==="selected")return true;
      return resolvesPhrase(raw(t),a.phrase??raw(t.slice(a.from,a.to)),d.encoder);
    };
    // A selector may refer to expansion text that is absent from both
    // templates. Defer only unchanged dynamic selectors with the same
    // wildcard inputs. Never excuse the loss of a visible literal match.
    const references=wildcardReferences(text);
    const unchanged=references.length>0&&equal(references,wildcardReferences(result.text));
    const deferred=new Set();
    const valid=d.anchors.filter(a=>{
      if(resolved(result.text,a))return true;
      if(!unchanged||a.phrase==null||resolved(text,a))return false;
      deferred.add(a.group);
      return true;
    });
    const alive=new Set(valid.map(a=>a.group));
    const wasAlive=new Set(doc.anchors.filter(a=>deferred.has(a.group)||resolved(text,a)).map(a=>a.group));
    if((d.encoder.counterfactual??"none")!=="none") {
      const names=(d.encoder.counterfactual_groups||"").split(",").map(n=>n.trim()).filter(Boolean);
      const usable=set=>d.groups.some(x=>set.has(x.id)&&(!names.length||names.includes(x.name)));
      if(usable(wasAlive)&&!usable(alive))
        throw Error("Counterfactual editing needs the "+g.name+" text. Choose another counterfactual group or disable counterfactual editing first.");
    }
    // SLRD resolves every selector, including first/all backed by ranges.
    // A second valid selector in the same group cannot rescue a missing one.
    if(valid.length!==d.anchors.length) {
      const missing=d.anchors.find(a=>!valid.includes(a));
      throw Error("The "+documentGroup(missing.group).name+" target “"+
        (missing.phrase??result.text.slice(missing.from,missing.to))+"” would no longer match the prompt.");
    }
    validate(d,result.text);
    if(state.current.length&&!state.active&&!confirm((preset?"Replace":"Remove")+" the "+g.name+
        " text? It is not saved as a preset. Undo restores it."))return false;
    const count=(source,group)=>source.anchors.filter(a=>a.group===group).length;
    const shared=doc.groups.filter(x=>x.id!==id&&count(d,x.id)<count(doc,x.id)).map(x=>x.name);
    const notes=shared.length?["The replaced text was also assigned to "+shared.join(", ")+"."]:[];
    if(deferred.size)notes.push("Check dynamic targets after wildcard expansion in "+
      [...deferred].map(group=>documentGroup(group).name).join(", ")+".");
    const edited=(d.encoder.counterfactual_groups||"").split(",").map(n=>n.trim()).filter(Boolean);
    if((d.encoder.counterfactual??"none")!=="none"&&
        doc.groups.some(x=>edited.includes(x.name)&&wasAlive.has(x.id)&&!alive.has(x.id)))
      notes.push("Counterfactual editing now has text only in "+
        doc.groups.filter(x=>edited.includes(x.name)&&alive.has(x.id)).map(x=>x.name).join(", ")+".");
    pendingLinks.delete(id);
    switchingPreset=true;
    try { cm.apply(result.changes,d); }
    finally { switchingPreset=false; }
    if(notes.length)message.textContent=[message.textContent,...notes].filter(Boolean).join(" ");
    return true;
  }
  const linkPreset=(id,preset)=>{
    if(trial||documentGroup(id)?.preset===preset)return;
    cm.set({...doc,groups:doc.groups.map(g=>g.id===id?{...g,preset}:g)});
  };
  const pendingLinks=new Map();
  async function savePreset(id) {
    const g=documentGroup(id), fragments=captureGroup(text,doc,id), ticket=serial;
    if(!fragments.length)throw Error("Assign prompt text to "+g.name+" first.");
    const expectedSig=signature(fragments,doc,g.name);
    const name=window.prompt("Name the new "+g.name+" preset","");
    if(name===null)return;
    // Equal text does not imply the same choice. A later Save as or an
    // explicit switch to a duplicate preset owns the link.
    const request={};
    pendingLinks.set(id,request);
    try {
      const created=await library.create(g.name,name.trim(),fragments);
      if(ticket!==serial||!cm||pendingLinks.get(id)!==request)return;
      const live=documentGroup(id);
      if(live&&live.name===g.name&&live.preset===g.preset&&
          signature(captureGroup(text,doc,id),doc,live.name)===expectedSig)linkPreset(id,created);
    } finally {
      if(pendingLinks.get(id)===request)pendingLinks.delete(id);
    }
  }
  async function updatePreset(id) {
    const g=documentGroup(id), {edited,current}=presetState(text,doc,g,library.presets);
    if(!edited||!current.length)return;
    if(!confirm("Replace preset “"+edited.name+"” with the current "+g.name+" text? Prompts that already contain the old text keep it."))return;
    await library.update(edited,{fragments:current});
  }
  function managePresets(id) {
    active=id;setAssignment(false);drawGroups();
    showPage("Settings");presetPanel.parentElement.open=true;
    presetPanel.parentElement.scrollIntoView({block:"nearest"});
    library.refresh();
  }
  async function choosePreset(el,id) {
    const value=el.value;
    try {
      if(value==="none")loadPreset(id,null);
      else if(value.startsWith("preset:")) {
        const preset=library.presets.find(p=>"preset:"+p.id===value);
        if(!preset)throw Error("This group preset no longer exists.");
        loadPreset(id,preset);
      } else if(value==="save")await savePreset(id);
      else if(value==="update")await updatePreset(id);
      else if(value==="manage")managePresets(id);
    } finally {if(cm&&el.isConnected)syncPresets();}
  }
  function buildPresetPanel(host) {
    presetPanel=host;
    const status=element("div",host);
    const list=element("div",host);
    const create=element("div",host,null,{className:"preset-item"}),r=row(create);
    const name=element("input",r,null,{type:"text",placeholder:"New preset name",ariaLabel:"New preset name",value:presetDraft.name});
    const body=element("textarea",create,null,{placeholder:"Preset text",ariaLabel:"New preset text",value:presetDraft.text});
    name.oninput=()=>presetDraft.name=name.value;
    body.oninput=()=>presetDraft.text=body.value;
    button(r,"Create preset",async()=>{
      const g=get(), value=body.value.replace(/\r\n?/g,"\n").trim(), submitted={...presetDraft};
      if(!value)throw Error("Enter the preset text.");
      await library.create(g.name,name.value.trim(),[{text:value,marks:[{from:0,to:value.length,mode:"selected"}]}]);
      if(!equal(presetDraft,submitted))return;
      presetDraft={name:"",text:""};
      name.value=body.value="";
    });
    const copy=row(host);
    const others=element("select",copy,null,{ariaLabel:"Presets of other groups",style:"flex:1"});
    const copyButton=button(copy,"Copy",async()=>{
      const p=library.presets.find(x=>x.id===others.value);
      if(!p)throw Error("Select a preset to copy.");
      await library.create(get().name,p.name,p.fragments);
    });
    presetView={status,list,create,copy,others,copyButton,items:new Map(),group:null};
  }
  function presetItem(id) {
    const item=document.createElement("div");
    item.className="preset-item";
    const r=row(item), current=()=>library.presets.find(p=>p.id===id);
    const name=element("input",r,null,{type:"text",ariaLabel:"Preset name"});
    let shown="", rev=0, dirtyRev;
    name.oninput=()=>{
      if(name.value===shown)dirtyRev=undefined;
      else if(dirtyRev===undefined)dirtyRev=rev;
    };
    name.onchange=safe(async()=>{
      const p=current();
      if(!p)throw Error("This group preset no longer exists.");
      const target=dirtyRev!==undefined?{...p,revision:dirtyRev}:p;
      dirtyRev=undefined;
      try{await library.update(target,{name:name.value.trim()});}
      catch(e){
        const latest=current();
        shown=latest?.name??"";rev=latest?.revision??0;
        name.value=shown;throw e;
      }
    });
    button(r,"Load",()=>{
      const p=current();
      if(!p)throw Error("This group preset no longer exists.");
      if(loadPreset(active,p))showPage("Prompt");
    });
    button(r,"Delete",async()=>{
      const p=current();
      if(!p)throw Error("This group preset no longer exists.");
      if(confirm("Delete preset “"+p.name+"”? Text in existing prompts is unchanged."))await library.remove(p);
    });
    const body=element("div",item,null,{className:"preset-text"});
    return {item,update(p) {
      // Keep a name that is being edited when the library changes elsewhere.
      if(name.value===shown){name.value=p.name;shown=p.name;rev=p.revision;dirtyRev=undefined;}
      else if(p.name===shown){dirtyRev=p.revision;rev=p.revision;}
      body.textContent=p.fragments.map(f=>f.text).join("\n");
    }};
  }
  // Existing rows stay mounted, so a library change never interrupts typing.
  function drawPresetPanel() {
    const {status,list,create,copy,others,copyButton,items}=presetView;
    const g=doc.groups.find(x=>x.id===active);
    presetPanel.parentElement.firstChild.textContent="Text presets"+(g?" · "+g.name:"");
    status.replaceChildren();
    if(library.error) {
      element("div",status,library.error,{className:"message"});
      button(status,"Retry",()=>library.refresh());
    }
    list.hidden=create.hidden=!g;
    copy.hidden=true;
    if(!g) {
      element("small",status,"Select a group in the Prompt view to manage its presets.");
      return;
    }
    if(presetView.group!==g.id) {items.clear();list.replaceChildren();presetView.group=g.id;}
    const {own}=presetState(text,doc,g,library.presets);
    if(!own.length&&!library.error)element("small",status,"No presets for "+g.name+". Save the current group text or write a new preset.");
    for(const [id,row] of items)if(!own.some(p=>p.id===id)){row.item.remove();items.delete(id);}
    const rows=own.map(p=>{
      if(!items.has(p.id))items.set(p.id,presetItem(p.id));
      const row=items.get(p.id);
      row.update(p);
      return row.item;
    });
    // Order the other rows around the focused one. Moving it would drop its focus.
    const focused=rows.find(x=>x.contains(document.activeElement));
    let reached=!focused;
    for(const item of rows) {
      if(item===focused)reached=true;
      else if(reached)list.append(item);
      else list.insertBefore(item,focused);
    }
    const rest=library.presets.filter(p=>p.group!==g.name)
      .sort((a,b)=>a.group.localeCompare(b.group)||a.name.localeCompare(b.name));
    const chosen=others.value;
    others.replaceChildren();
    for(const p of rest)element("option",others,p.group+" / "+p.name,{value:p.id});
    if(rest.some(p=>p.id===chosen))others.value=chosen;
    copyButton.textContent="Copy to "+g.name;
    copy.hidden=!rest.length;
  }
  const unsubscribe=library.subscribe(()=>{if(cm&&doc){syncPresets();drawPresetPanel();}});
  function assign(point,alt) {
    if ((!assigning && !alt)||!get()) return;
    let {from,to}=cm.selection();
    if (from===to) from=to=point;
    const span=assignmentSpan(text,from,to);
    if (!span) return;
    [from,to]=span;
    change(d=>{
      const i=d.anchors.findIndex(a=>a.group===active && (a.from===from&&a.to===to ||
        a.phrase===text.slice(from,to)));
      if (i>=0) d.anchors.splice(i,1);
      else d.anchors.push({id:uid(),group:active,from,to,mode});
    });
  }
  function drawGroups() {
    const doc=displayed(), options=effective(schema[1],doc.options);
    table.replaceChildren();presetRows=new Map();groupButtons=new Map();
    if (!get()) {active=undefined;setAssignment(false);}
    if(modeButton)modeButton.disabled=!get();
    if(assignSelectionButton)assignSelectionButton.disabled=!get();
    if(groupHeading)groupHeading.textContent="Groups · "+doc.groups.length;
    if(assignmentHint) {
      assignmentHint.textContent=get()?(assigning?"Click a comma-separated phrase to toggle ":"Alt-click a phrase to assign to ")+get().name:doc.groups.length?"Select a group to assign phrases, or edit the prompt normally.":"Add a group to begin assigning prompt text.";
      assignmentHint.style.color=get()?.color||"";
    }
    const signed=options.mode==="independent_residual" && options.residual_parameterization==="signed_coefficient";
    const heading=element("div",table,null,{className:"group-row group-head"});
    for(const text of ["On","","Group","Text preset",signed?"Coeff.":"Gain / str.","Stage"])element("span",heading,text);
    if(!doc.groups.length){
      const empty=element("div",table,null,{style:"padding:10px;font-size:12px"});
      element("div",empty,rawDoc?"Create a group or import the targets from your existing semantic nodes.":
        "Text-only preset · no semantic groups saved. Load a profile or create groups.");
      const controls=row(empty);
      if(!rawDoc)button(controls,"Open profiles",()=>showPage("Settings"));
      button(controls,"Import existing targets",()=>start(true));
    }
    for (const g of doc.groups) {
      const r=element("div",table,null,{className:"group-row"}),o=g.overrides;
      r.style.setProperty("--group-color",g.color);
      const edit=fn=>change(d=>fn(d.groups.find(x=>x.id===g.id),d));
      const count=doc.anchors.filter(a=>a.group===g.id).length;
      if (g.id===active) r.classList.add("active");
      input(r,"checkbox",g.enabled,v=>edit(x=>x.enabled=v),{title:"Guidance enabled only. Targets still resolve and can participate in counterfactual editing."});
      input(r,"color",g.color,v=>edit(x=>x.color=v),{title:"Group colour"});
      const groupButton=button(r,g.name+" · "+count,()=>toggleGroup(g.id),g.id===active?"Deselect "+g.name+" and return to Edit mode":"Assign to "+g.name+" · "+count+" targets");
      groupButton.classList.add("group-select");groupButton.style.color=g.color;
      groupButton.setAttribute("aria-pressed",String(g.id===active));
      groupButtons.set(g.id,groupButton);
      const preset=element("select",r,null,{className:"preset-select",ariaLabel:"Preset for "+g.name});
      preset.onchange=safe(()=>choosePreset(preset,g.id));
      drawPresetSelect(preset,documentGroup(g.id));presetRows.set(g.id,preset);
      const kind=signed?"coefficient":o.strength!=null?"strength":"gain";
      const def=signed?options.residual_coefficient:kind==="strength"?options.strength:
        options.strength?2**options.strength:options.gain;
      const setValue=(k,v)=>edit(x=>{
        if(k!=="coefficient"){delete x.overrides.gain;delete x.overrides.strength;}
        if(v==="")delete x.overrides[k];else x.overrides[k]=v;
      });
      input(r,"number",o[kind],v=>setValue(kind,v),{step:"any",min:overrideRanges[kind][0],max:overrideRanges[kind][1],placeholder:String(def),title:kind+" · blank inherits "+def,ariaLabel:kind+" for "+g.name});
      const stageName=v=>({inherit:"ASAG",all:"All stages",planner_only:"Planner",refinement_only:"Refinement",intermediate_only:"Intermediate",final_only:"Final",planner_and_intermediate:"Planner + intermediate"}[v]??v.replaceAll("_"," "));
      const inherited="__inherit_group__";
      const stage=select(r,[inherited,...schema[1].stage_scope[0]],o.stage??inherited,v=>edit(x=>{
        if(v===inherited) delete x.overrides.stage;else x.overrides.stage=v;
      }),v=>v===inherited?"↳ "+stageName(options.stage_scope):stageName(v));
      stage.title=o.stage==null?"Inherited: "+stageName(options.stage_scope):"Group stage: "+stageName(o.stage);
      r.onclick=e=>{if(e.target===r)toggleGroup(g.id);};
    }
    if(cm)drawPresetPanel();
    drawAdvanced=()=>{
      advanced.replaceChildren();
      const doc=displayed(), options=effective(schema[1],doc.options);
      const signed=options.mode==="independent_residual" && options.residual_parameterization==="signed_coefficient";
      const g=get();
      if (!g) {
        element("small",advanced,"Select a group in the Prompt view to edit its details.");
        return;
      }
      const o=g.overrides, controls=row(advanced);
      input(element("label",controls,"Name"),"text",g.name,v=>change((d,x)=>{
        d.encoder.counterfactual_groups=(d.encoder.counterfactual_groups||"").split(",").map(n=>n.trim()===x.name?v:n).join(",");
        x.name=v;
      }),{title:"Group name"});
      if (!signed) {
        const gain=o.gain??(o.strength!=null?2**o.strength:options.strength?2**options.strength:options.gain);
        const label=element("label",controls,"Gain ×"+gain);
        const slide=input(label,"range",Math.log2(gain),v=>change((_,x)=>{
          delete x.overrides.strength;x.overrides.gain=2**Number(v);
        }),{min:-8,max:8,step:.01});
        slide.oninput=()=>label.firstChild.textContent="Gain ×"+(2**slide.valueAsNumber).toPrecision(5);
        input(element("label",controls,"Strength"),"number",o.strength,v=>change((_,x)=>{
          delete x.overrides.gain;
          if(v==="")delete x.overrides.strength;else x.overrides.strength=v;
        }),{min:-8,max:8,step:"any",placeholder:String(Math.log2(gain))});
      }
      for (const k of ["sigma_start","sigma_end","schedule","blocks"]) {
        const label=element("label",controls,k);
        const set=v=>change((_,x)=>{if(v==="")delete x.overrides[k];else x.overrides[k]=v;});
        if(k==="schedule") select(label,["",...schema[1].schedule[0]],o[k]??"",set).title="Inherit "+options[k];
        else input(label,k==="blocks"?"text":"number",o[k],set,{step:"any",placeholder:String(options[k])});
      }
      button(controls,"Reset",()=>change((_,x)=>x.overrides={}));
      button(controls,"Duplicate",()=>change((d,x)=>{
        const copy={...x,id:uid(),name:x.name+"_copy"};
        d.groups.push(copy);
        d.anchors.push(...d.anchors.filter(a=>a.group===x.id).map(a=>({...a,id:uid(),group:copy.id})));
        active=copy.id;
      }));
      button(controls,"Delete",()=>change((d,x)=>{
        const prior=(d.encoder.counterfactual_groups||"").split(",").map(n=>n.trim()).filter(Boolean);
        const remaining=prior.filter(n=>n!==x.name);
        if((d.encoder.counterfactual??"none")!=="none" && prior.length && !remaining.length)
          throw Error("Choose another counterfactual group or disable counterfactual editing before deleting this group.");
        d.groups=d.groups.filter(y=>y!==x);d.anchors=d.anchors.filter(a=>a.group!==x.id);
        if(d.slots) {
          d.slots=d.slots.filter(s=>s.group!==x.id);
          for(const s of d.slots)if(s.dormant)s.dormant=s.dormant.filter(a=>a.group!==x.id);
        }
        d.encoder.counterfactual_groups=remaining.join(",");
      }));
      const list=section(advanced,"Assignments · "+g.name);
      for (const a of doc.anchors.filter(a=>a.group===active)) {
        const r=row(list);
        element("span",r,a.phrase??text.slice(a.from,a.to)).dataset.anchorId=a.id;
        select(r,a.phrase?["all","first"]:["selected","all","first"],a.mode,v=>change(d=>d.anchors.find(x=>x.id===a.id).mode=v));
        button(r,"Remove",()=>change(d=>d.anchors=d.anchors.filter(x=>x.id!==a.id)));
      }
    };
    drawAdvanced();
  }
  function drawGlobal() {
    const previous=new Map([...global.querySelectorAll("details")].map(x=>[x.querySelector("summary")?.textContent,x.open]));
    global.replaceChildren();
    const primary=new Set(["enabled","mode","gain","strength","stage_scope","sigma_start","sigma_end","schedule","blocks","residual_parameterization","residual_coefficient"]);
    const title=k=>k.replaceAll("_"," ").replace(/^./,c=>c.toUpperCase());
    const doc=displayed(), o=effective(schema[1],doc.options), residual=o.mode==="independent_residual", independent=residual&&o.budget==="independent";
    const signed=residual&&o.residual_parameterization==="signed_coefficient";
    for (const [i,fields] of schema.entries()) {
      const panels=i?[
        ["Guidance defaults",Object.entries(fields).filter(([k])=>primary.has(k)),true],
        ["Advanced guidance",Object.entries(fields).filter(([k])=>!primary.has(k)&&!runtime.has(k)),false],
        ["Execution and diagnostics",Object.entries(fields).filter(([k])=>runtime.has(k)),false]
      ]:[["Encoding and counterfactual",Object.entries(fields),false]];
      for(const [name,entries,open] of panels) {
      const area=section(global,name,previous.get(name)??open);
      area.classList.add("settings-grid");
      for (const [k,[type,info]] of entries) {
        const local=runtime.has(k),key=i?"options":"encoder";
        const value=local?workflow()[k]??info?.default:doc[key][k]??info?.default??type[0];
        const label=element("label",area,title(k)+(local?" ◇":""),{title:info?.tooltip||k});
        const set=v=>{
          if((type==="FLOAT"||type==="INT")&&(typeof v!=="number"||!Number.isFinite(v)||
              type==="INT"&&!Number.isInteger(v)))throw Error(k+": enter a valid number.");
          if(local){workflow()[k]=v;stale();node.graph?.change?.();return;}
          change(d=>{
            d[key][k]=v;
            if(k==="gain")d.options.strength=0;
            if(k==="strength")d.options.gain=1;
            d[key]=sparse(schema[i],d[key]);
          });
        };
        const el=Array.isArray(type)?select(label,type,value,set):
          input(label,type==="BOOLEAN"?"checkbox":type==="STRING"?"text":"number",value,set,
            {step:"any",...(info?.min!=null?{min:info.min,max:info.max}:{})});
        el.disabled=(!!trial && !i)||(["gain","strength"].includes(k)&&signed)||(k==="residual_coefficient"&&!signed)
          ||(["mass_policy","selective_route"].includes(k)&&residual)
          ||(["budget","mass_basis","residual_parameterization"].includes(k)&&!residual)
          ||(["normalization","correction_limit","projection"].includes(k)&&!independent)
          ||(k.endsWith("_retention")&&!(independent&&o.projection));
      }
      }
    }
    element("small",global,"◇ Workflow setting · ASAG supplies execution when connected.");
  }

  function toggleGroup(id) {
    active=active===id?undefined:id;
    setAssignment(active!==undefined);
    drawGroups();
  }
  function setAssignment(value) {
    assigning=!!value && !!get();
    modeButton?.setAttribute("aria-pressed",String(assigning));
    editModeButton?.setAttribute("aria-pressed",String(!assigning));
  }
  function build() {
    const tabs=element("nav",main,null,{className:"tabs",ariaLabel:"Semantic control center views"});
    const editorPage=element("div",main,null,{className:"editor-page"});
    const settingsPage=element("div",main,null,{className:"secondary-page",hidden:true});
    const inspectPage=element("div",main,null,{className:"secondary-page",hidden:true});
    const pages=[["Prompt",editorPage],["Settings",settingsPage],["Inspect",inspectPage]];
    const tabButtons=[];
    showPage=name=>{
      pages.forEach(([label,page],i)=>{page.hidden=label!==name;tabButtons[i].setAttribute("aria-pressed",String(label===name));});
    };
    for(const [label] of pages)tabButtons.push(button(tabs,label,()=>showPage(label)));
    showPage("Prompt");
    const groups=element("div",editorPage,null,{className:"group-area"}),bar=row(groups);
    groupHeading=element("span",bar,"Groups",{className:"groups-title"});
    const newName=input(bar,"text","",()=>{},{placeholder:"New group name",ariaLabel:"New group name",style:"width:132px"});
    const addGroup=()=>{
      change(d=>{
        let i=d.groups.length;
        while(d.groups.some(g=>g.name==="group"+(i+1))) i++;
        const g=palette(i);if(newName.value.trim())g.name=newName.value.trim();
        if(!validName.test(g.name)||d.groups.some(x=>x.name===g.name))throw Error("Choose a unique group name using letters, digits, _ or -.");
        d.groups.push(g);active=g.id;
      });
      newName.value="";
    };
    button(bar,"+ Group",addGroup);
    newName.onkeydown=safe(e=>{if(e.key==="Enter"){e.preventDefault();addGroup();}});
    button(bar,"Solo / restore",()=>{
      if(!rawDoc)return;
      if(doc.solo && !trial) {
        // Explicit recovery of documents saved by older editors.
        change(d=>{d.groups.forEach(g=>g.enabled=d.solo[g.id]??g.enabled);
          d.include_inline=d.solo.inline;delete d.solo;});
        return;
      }
      if(trialKind==="solo") {
        const before=previousTrial;previousTrial=null;
        setTrial(before,before?"profile":null);return;
      }
      if(!get())return;
      previousTrial=trial;
      const next=clone(displayed());next.include_inline=false;
      next.groups.forEach(g=>g.enabled=g.id===active);
      setTrial(next,"solo");
    });
    button(bar,"Details",()=>{showPage("Settings");advanced.parentElement.open=true;},"Active group details");
    trialControls=row(groups);trialControls.hidden=true;
    trialLabel=element("span",trialControls,"");
    button(trialControls,"Commit trial",commitTrial);
    button(trialControls,"Discard trial",()=>{previousTrial=null;setTrial(null);});
    table=element("div",groups,null,{className:"group-table"});
    advanced=section(settingsPage,"Active group · overrides and assignments");
    advanced.parentElement.ontoggle=()=>{if(advanced.parentElement.open && doc)drawGroups();};
    buildPresetPanel(section(settingsPage,"Text presets"));
    const tools=row(editorPage);tools.classList.add("assignment-bar");
    editModeButton=button(tools,"Edit",()=>{setAssignment(false);drawGroups();},"Edit prompt text normally");
    modeButton=button(tools,"Assign",()=>{setAssignment(true);drawGroups();},"Click anywhere in a comma-separated phrase to toggle it, or drag to select a narrower range");
    setAssignment(false);
    select(tools,["selected","all","first"],mode,v=>mode=v,v=>({selected:"This occurrence",all:"All occurrences",first:"First occurrence"}[v]));
    assignSelectionButton=button(tools,"Assign selection",()=>assign(cm.selection().from,true));
    button(tools,"Undo",()=>cm.undo());button(tools,"Redo",()=>cm.redo());
    assignmentHint=element("div",editorPage,"",{className:"assignment-hint"});
    const host=element("div",editorPage,null,{className:"prompt"});
    cm=editor(host,text,doc,update,assign);
    const search=row(editorPage);search.classList.add("wildcard-bar");
    const list=element("datalist",search,null,{id:"wc"+uid()});
    const query=input(search,"text","",()=>{},{placeholder:"__wildcard__"});
    query.setAttribute("list",list.id);
    query.onfocus=safe(async()=>{
      if(list.children.length) return;
      const result=await (await api.fetchApi("/impact/wildcards/list")).json();
      for(const token of result.data) element("option",list,null,{value:token});
    });
    button(search,"Replace / insert",()=>{
      if(!/^__[\p{L}\p{M}\p{N}_.+*/\\-]+?__$/u.test(query.value))throw Error("Select an Impact reference.");
      let {from,to}=cm.selection();
      const bounds=unit(text,from,to);
      if(bounds&&text.slice(...bounds).startsWith("__")) [from,to]=bounds;
      cm.insert(from,to,query.value);
    });
    global=element("div",settingsPage);
    const profiles=section(settingsPage,"Profiles and comparison",true);
    const pickerRow=row(profiles);
    const profileList=element("select",pickerRow,null,{ariaLabel:"Saved profiles",style:"flex:1;min-width:120px"});
    button(pickerRow,"Save as…",()=>{
      if(doc.solo||trialKind==="solo")throw Error("Restore solo first.");
      // Native naming dialog avoids relying on text focus inside the graph canvas.
      const name=window.prompt("Name the new profile", "");
      if(name===null)return;
      if(!name.trim())throw Error("Enter a non-empty profile name.");
      saveProfile("$"+name.trim());
    },"Save the current prompt and groups under a new name");
    const slots=row(profiles);
    const selectedProfile=()=>{
      if(doc.solo||trialKind==="solo")throw Error("Restore solo first.");
      const profile=node.properties.semantic_profiles?.[profileKey];
      if(!profile)throw Error("Select a saved profile.");
      return profile;
    };
    function saveProfile(key) {
      if(doc.solo||trialKind==="solo")throw Error("Restore solo first.");
      const profiles=node.properties.semantic_profiles??={};
      if(Object.hasOwn(profiles,key)&&!confirm("Replace profile “"+key.slice(1)+"”?"))return;
      const snapshot=persistedCoordinates(text,displayed(),separator);
      validate(snapshot.doc,snapshot.text);
      profiles[key]={version:2,text:snapshot.text,document:snapshot.doc};
      profileKey=key;
      refreshProfiles();
      node.graph?.change?.();
      message.textContent="Saved profile “"+key.slice(1)+"”. Save the workflow to retain it.";
    }
    const overwrite=button(slots,"Update profile",()=>{
      selectedProfile();
      saveProfile(profileKey);
    },"Replace the selected profile with the current prompt and groups");
    const loadProfile=button(slots,"Load profile",async()=>{
      const profile=selectedProfile();
      if(profile.version!==2)throw Error("This profile stores policy only. Apply policy, commit the trial and save a complete profile to include the prompt.");
      if(typeof profile.text!=="string")throw Error("Invalid profile prompt.");
      const next=clone(profile.document);
      validate(next,profile.text);
      if(next.solo)throw Error("Profile contains an unsupported solo state.");
      // Keep the destination document identity; group/anchor identities and
      // ranges belong to the snapshot. Do not share clipboard identity across boxes.
      next.id=doc.id;
      editorCoordinates(profile.text,next);
      if(!confirm("Replace the current prompt, groups, annotations and guidance with this profile? This clears editor undo history and saves to the current preset."))return;
      await load(profile.text,next,"Unsaved changes",true);
    },"Restore the complete prompt and group settings");
    const applyPolicy=button(slots,"Apply policy",()=>{
      if(!rawDoc)throw Error("Load a complete profile or edit semantic settings before applying policy.");
      const saved=selectedProfile();
      if(saved.version!==undefined&&saved.version!==2)throw Error("Unsupported profile version.");
      const profile=saved.version===2?saved.document:saved;
      if(saved.version===2)validate(profile,saved.text);
      const next=clone(doc),unmatched=[];
      next.options=clone(profile.options);next.include_inline=profile.include_inline??doc.include_inline??true;
      for(const item of profile.groups) {
        const g=next.groups.find(g=>g.id===item.id)??next.groups.find(g=>g.name===item.name);
        if(g){g.enabled=item.enabled;g.overrides=clone(item.overrides);}
        else unmatched.push(item.name);
      }
      validate(next,text);setTrial(next,"profile");
      if(unmatched.length)message.textContent="Profile groups not present in this prompt: "+unmatched.join(", ");
    },"Preview policy only, leaving the prompt and annotations unchanged");
    const removeProfile=button(slots,"Delete profile",()=>{
      const library=node.properties.semantic_profiles;
      if(!profileKey||!library||!Object.hasOwn(library,profileKey))throw Error("Select a saved profile.");
      if(!confirm("Delete profile “"+profileKey.slice(1)+"”? The current prompt is unchanged."))return;
      delete library[profileKey];
      profileKey="";
      refreshProfiles();
      node.graph?.change?.();
      message.textContent="Profile deleted. Save the workflow to retain the change.";
    });
    function refreshProfiles() {
      const library=node.properties.semantic_profiles||{};
      const keys=Object.keys(library).filter(key=>key.startsWith("$")&&key.length>1).sort((a,b)=>a.localeCompare(b));
      if(!keys.includes(profileKey))profileKey="";
      profileList.replaceChildren();
      element("option",profileList,keys.length?"Select a saved profile…":"No saved profiles",{value:""});
      for(const key of keys)element("option",profileList,key.slice(1)+(library[key]?.version===2?"":" (policy only)"),{value:key});
      profileList.value=profileKey;
      syncProfileControls();
    }
    function syncProfileControls() {
      const profile=node.properties.semantic_profiles?.[profileKey];
      const available=!!profile;
      overwrite.disabled=removeProfile.disabled=!available;
      applyPolicy.disabled=!available||!rawDoc;
      applyPolicy.title=rawDoc?"Preview policy only, leaving the prompt and annotations unchanged":"Load a complete profile or edit semantic settings first";
      loadProfile.disabled=!available||profile.version!==2;
      loadProfile.title=available&&profile.version!==2?"Legacy policy-only profile. Use Apply policy or update it with a complete snapshot.":"Restore the complete prompt and group settings";
    }
    profileList.onchange=safe(()=>{profileKey=profileList.value;syncProfileControls();});
    refreshProfileAvailability=syncProfileControls;
    refreshProfiles();
    element("small",profiles,"Save as creates a named profile. Load restores the prompt and groups. Apply policy previews guidance only. Profiles are retained with the workflow.");
    const exports=section(inspectPage,"Export legacy syntax");
    element("small",exports,"Legacy text loses exact occurrence positions. Use the structured workflow for replay.");
    for(const key of ["targets","overrides"])button(exports,"Copy "+key,async()=>{
      const rows=doc.groups.map(g=>{
        const parts=key==="targets"?doc.anchors.filter(a=>a.group===g.id).map(a=>a.phrase??text.slice(a.from,a.to)):
          Object.entries(g.overrides).map(([k,v])=>k+"="+v);
        if(parts.some(v=>/[|\r\n]/.test(v)))throw Error("Legacy syntax cannot represent this selection.");
        return parts.length?g.name+": "+parts.join(key==="targets"?" | ":" "):"";
      }).filter(Boolean);
      await navigator.clipboard.writeText(rows.join("\n"));
    });
    preview=section(inspectPage,"Selectors and overrides");
    preview.parentElement.ontoggle=()=>{if(doc)preview.textContent=syntax(displayed(),text);};
    preview.style.whiteSpace="pre-wrap";
    const results=section(inspectPage,"Resolved execution · token inspector",true);
    inspector=element("b",results,"No execution yet");
    resolved=element("div",results,null,{style:"white-space:pre-wrap;line-height:1.9;user-select:text"});
    report=element("pre",results);
    redraw();
  }

  async function schemas() {
    if(!schema) schema=await Promise.all(types.map(async (type,i)=>{
      const response=await api.fetchApi("/object_info/"+type);
      const input=(await response.json())[type]?.input;
      if(!input?.optional?.[i?"semantic_policy":"semantic_selection"])throw Error("Install compatible SLRD nodes.");
      return fields(input);
    }));
    return schema;
  }
  async function load(str,data,state,persist=false) {
    const ticket=++serial; revision++;latestJob=null;
    cm?.destroy();cm=null;main.replaceChildren();message.textContent="";
    trial=null;trialKind=null;previousTrial=null;node.__semanticTrial=null;trialLabel=null;trialControls=null;assignmentHint=null;groupHeading=null;
    refreshProfileAvailability=null;
    menu.open=false;
    rawText=str;rawDoc=data??null;separator="\n";
    // The editor is a workflow preference, while annotations belong to the
    // selected preset. A text-only preset must not tear down the editor or
    // inherit the previous preset's semantic document.
    if(rawDoc||semanticLinked()||(node.properties.semantic_editor_enabled===undefined&&
        Object.keys(node.properties.semantic_profiles||{}).length))
      node.properties.semantic_editor_enabled=true;
    editorActive=!!(rawDoc||node.properties.semantic_editor_enabled);
    node.__semantic=rawDoc;
    doc=rawDoc??(editorActive?{version:1,id:uid(),groups:[],anchors:[],encoder:{},options:{}}:null);
    text=str;widget.value=str;node.__boxError=false;
    widget.type=editorActive?"hidden":originalType;widget.hidden=editorActive;
    show(state);assigning=false;invalid=editorActive;
    toggle.textContent=doc?"Remove semantics":"Semantic mode";
    (doc?menuItems:primaryActions).append(toggle);
    migrateButton.hidden=editorActive;
    main.hidden=!editorActive;
    node.setDirtyCanvas?.(true,true);
    if(!editorActive)return;
    if (node.size && node.setSize && (node.size[0]<590 || node.size[1]<650))
      node.setSize([Math.max(node.size[0],640),Math.max(node.size[1],740)]);
    try {
      validate(doc,str);
      const coordinates=editorCoordinates(str,doc);
      // A profile load starts from the mounted editor, so its schema is
      // already available. Restore and publish the draft without an await gap.
      if(!schema)await schemas();
      if(ticket!==serial)return;
      ({text,doc,separator}=coordinates);
      if(coordinates.staleSlots)message.textContent="The remembered positions that were invalid or outdated were dropped.";
      active=undefined;
      build();invalid=false;
      if(persist)actions.change(str,data);
    } catch(e) {
      if(ticket!==serial)return;
      cm?.destroy();cm=null;main.replaceChildren();error(e);
      element("b",main,"Semantic document unavailable · read-only");
      element("pre",main,rawText);
      button(main,"Retry editor",()=>load(rawText,rawDoc,state));
      button(main,"Export document",async()=>navigator.clipboard.writeText(JSON.stringify({text:rawText,semantic_document:rawDoc},null,2)));
      if(/Mixed line endings/.test(String(e)))button(main,"Normalize line endings",async()=>{
        if(!confirm("Normalize line endings to LF? This changes the prompt text and updates all anchors."))return;
        const copy=clone(rawDoc??doc),map=i=>rawText.slice(0,i).replace(/\r\n?/g,"\n").length;
        for(const a of copy.anchors)if(!("phrase" in a)){
          if(rawText[a.from-1]==="\r"&&rawText[a.from]==="\n"||rawText[a.to-1]==="\r"&&rawText[a.to]==="\n")
            throw Error("Annotation splits a line separator. Export the document before removing semantics.");
          a.from=map(a.from);a.to=map(a.to);
        }
        const normalized=rawText.replace(/\r\n?/g,"\n");
        if(copy.slots&&copy.slots_text===textStamp(rawText)) {
          for(const s of copy.slots)s.from=map(s.from);
          copy.slots_text=textStamp(normalized);
        }
        await load(normalized,copy,"Unsaved changes",true);
      });
    }
  }
  async function start(importing) {
    const ticket=serial, source=widget.value;
    const [encoder,guidance]=await schemas();
    if(ticket!==serial||source!==widget.value)return;
    const options=defaults(guidance), prefs={};
    for(const key of runtime){prefs[key]=options[key];delete options[key];}
    let d={version:1,id:uid(),groups:[],anchors:[],encoder:defaults(encoder),options};
    if(importing) {
      const pair=types.map(type=>{
        const nodes=node.graph._nodes.filter(n=>n.comfyClass===type);
        const id=nodes.length===1?nodes[0].id:prompt(type+" node ID ("+nodes.map(n=>n.id).join(", ")+")");
        const selected=nodes.find(n=>String(n.id)===String(id));
        if(!selected)throw Error("Select an existing "+type);
        for(const input of selected.inputs||[]) {
          if(input.link==null)continue;
          const slot=input.name==="semantic_selection"?1:input.name==="semantic_policy"?2:null;
          if(slot!==null) {
            const link=node.graph.getLink?.(input.link)??node.graph.links?.get?.(input.link)??node.graph.links?.[input.link];
            if(link&&String(link.origin_id)===String(node.id)&&link.origin_slot===slot)continue;
            throw Error("Cannot import "+type+": "+input.name+" is supplied by another source. Legacy settings retained.");
          }
          if(input.widget&&input.name!=="text")
            throw Error("Cannot import "+type+": "+input.name+" is externally driven. Legacy settings retained.");
        }
        return values(selected);
      });
      d=migrate(d,source,...pair);
      for(const k of runtime) if(k in pair[1])prefs[k]=pair[1][k];
      if(!confirm("Import these assignments? Dynamic selectors remain resolved at execution.\n"+syntax(d,source)+"\n"+JSON.stringify({...d.options,...prefs})))return;
    }
    d.encoder=sparse(encoder,d.encoder);d.options=sparse(guidance,d.options);
    node.properties.semantic_workflow=importing?prefs:{...prefs,...node.properties.semantic_workflow};
    await load(source,d,"Unsaved changes",true);
  }
  const toggle=button(primaryActions,"Semantic mode",async()=>{
    if(!doc)return start(false);
    if(node.outputs?.slice(1,3).some(output=>output.links?.length))
      throw Error("Disconnect the semantic selection and policy links before removing semantic mode. The downstream nodes will use their manual settings.");
    if(!confirm(invalid?"Remove the unreadable semantic document? Export it first if you need to recover it. The prompt text is kept.":"Remove groups, annotations and guidance from this prompt?"))return;
    const source=rawText, hadDocument=!!rawDoc;
    node.properties.semantic_editor_enabled=false;
    node.graph?.change?.();
    await load(source,null,hadDocument?"Unsaved changes":status.textContent);
    if(hadDocument)actions.change(source,null);
  });
  const migrateButton=button(primaryActions,"Import nodes",()=>start(true));
  button(menuItems,"Retry",actions.retry);
  if(actions.discard)button(menuItems,"Discard draft",actions.discard);
  if(actions.exportDraft)button(menuItems,"Export draft",actions.exportDraft);
  function ordinary() {if(!doc && widget.value!==text){rawText=text=widget.value;actions.change(text,null);}}
  const elementInput=widget.inputEl??widget.element;
  elementInput?.addEventListener?.("input",ordinary);
  const callback=widget.callback;
  const wrappedCallback=function(...args){
    const result=callback?.apply(this,args);
    if(args.some(a=>a?.isTrusted))ordinary();
    return result;
  };
  widget.callback=wrappedCallback;
  function executed({detail}) {
    if (!doc||!report||!detail?.output)return;
    for(const [slot,key] of [[1,"semantic_report"],[2,"semantic_settings"]]){
      const value=detail.output[key]?.[0];
      if(!value||!node.outputs?.[slot]?.links?.some(id=>String(node.graph.links[id]?.target_id)===String(detail.node)))continue;
      const job=jobs.get(detail.prompt_id);
      if(!job || job.serial!==serial || detail.prompt_id!==latestJob)continue;
      if(slot===1){
        const result=JSON.parse(value), shared={};
        for(const g of result.groups||[])for(const n of g.rows)(shared[n]??=[]).push(g.name);
        result.shared_rows=Object.fromEntries(Object.entries(shared).filter(([,names])=>names.length>1));
        resolved.replaceChildren();
        const chars=Array.from(result.aligned_prompt??result.prompt);
        const spans=(result.groups||[]).flatMap(g=>g.occurrences.map(o=>({...o,name:g.name})));
        const cuts=[...new Set([0,chars.length,...spans.flatMap(o=>[o.start,o.end])])].sort((a,b)=>a-b);
        for(let i=1;i<cuts.length;i++){
          const start=cuts[i-1],end=cuts[i];
          const names=spans.filter(o=>o.start<=start&&o.end>=end).map(o=>o.name);
          const part=element("span",resolved,chars.slice(start,end).join(""),{title:names.join(", ")});
          const colors=names.map(name=>doc.groups.find(g=>g.name===name)?.color||"#76c9ff");
          if(colors.length)part.style.backgroundColor=colors[0]+"44";
          part.style.boxShadow=colors.map((c,i)=>"0 "+(2+i*2)+"px "+c).reverse().join(",");
        }
        report.textContent=JSON.stringify(result,null,2);
      }else report.textContent+="\n"+value;
      inspector.textContent=(job.revision===revision?"Current editor revision":"Stale result")+" · "+detail.prompt_id+
        " · conditioning and wildcard values belong to this execution only";
    }
  }
  api.addEventListener("executed",executed);
  function receipt(){
    const snapshot={serial,revision};
    return id=>{
      if(serial!==snapshot.serial)return;
      jobs.set(id,snapshot);latestJob=id;
      if(jobs.size>16)jobs.delete(jobs.keys().next().value);
      if(inspector)inspector.textContent="Queued · previous token details are historical";
      if(report)report.textContent="";
      resolved?.replaceChildren();
    };
  }
  return {load,status:show,receipt,invalid:()=>invalid||!!(doc&&rawText!==widget.value),
    ensureLinked(){if(!editorActive&&semanticLinked())return load(widget.value,null,status.textContent);},
    destroy(){unsubscribe();serial++;revision++;jobs.clear();latestJob=null;cm?.destroy();cm=null;node.__semanticTrial=null;root.remove();
      widget.type=originalType;widget.hidden=false;
      if(node.widgets?.includes(dom)) {
        if(typeof node.removeWidget==="function")node.removeWidget(dom);
        else {dom.onRemove?.();const i=node.widgets.indexOf(dom);if(i>=0)node.widgets.splice(i,1);}
      }
      if(widget.callback===wrappedCallback)widget.callback=callback;
      elementInput?.removeEventListener?.("input",ordinary);api.removeEventListener("executed",executed);}};
}
