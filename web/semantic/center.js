import {editor,unit} from "./editor.js";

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

function validate(doc) {
  if (!doc || doc.version!==1 || !doc.id || !Array.isArray(doc.groups) || !Array.isArray(doc.anchors))
    throw Error("Unsupported document. Update the semantic editor.");
  const names=new Set();
  for (const g of doc.groups) {
    if (!validName.test(g.name) || names.has(g.name)) throw Error("Use unique names with letters, digits, _ or -.");
    names.add(g.name);
  }
}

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
  validate(d);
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

export function mount(node,widget,api,actions) {
  const root=document.createElement("div");
  root.className="dsm-semantic";
  element("style",root,`
.dsm-semantic{height:100%;overflow:auto;background:var(--comfy-menu-bg,#25262a);color:var(--input-text,#eee);font:13px system-ui;padding:5px;box-sizing:border-box}
.dsm-semantic :is(button,input,select){background:var(--comfy-input-bg,#36383b);color:inherit;border:1px solid #8886;border-radius:4px;padding:3px;max-width:160px;font:inherit}
.dsm-semantic :is(button,summary){cursor:pointer}.dsm-semantic button:hover,.dsm-semantic .active{outline:1px solid #69baff}
.dsm-semantic details{border-top:1px solid #8885;padding:4px}.dsm-semantic summary{font-weight:600;padding:3px}
.dsm-semantic .row{display:flex;flex-wrap:wrap;gap:4px;align-items:center;margin:3px}
.dsm-semantic label{display:inline-flex;align-items:center;gap:4px;margin:3px}
.dsm-semantic input[type=number]{width:68px}.dsm-semantic input[type=color]{width:28px}
.dsm-semantic pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:300px;overflow:auto;user-select:text}
.dsm-semantic .prompt{min-height:145px;height:190px;resize:vertical;overflow:auto;background:var(--comfy-input-bg,#18191b)}
.dsm-semantic :disabled{opacity:.45}.dsm-semantic .status{color:#e6be78}
`);
  for (const event of ["keydown","pointerdown","wheel"]) root.addEventListener(event,e=>e.stopPropagation());
  const dom=node.addDOMWidget("semantic_snapshot","SEMANTIC_CENTER",root,{serialize:true,
    getMinHeight:()=>node.__semantic?320:36,getHeight:()=>node.__semantic?"100%":"36px"});
  dom.serialize=false;
  dom.serializeValue=()=>{
    if(!node.__semantic)return undefined;
    const managed=node.inputs?.some(i=>i.name==="state_control"&&i.link!=null);
    return JSON.stringify({document:managed?undefined:node.__semantic,workflow:node.properties.semantic_workflow||{}});
  };
  const row=p=>element("div",p,null,{className:"row"});
  const header=row(root), status=element("span",header,"Local workflow",{className:"status"});
  const message=element("div",root), main=element("div",root);
  const show=s=>status.textContent=s;
  const error=e=>message.textContent=e.message||String(e);
  const safe=fn=>async e=>{try{message.textContent="";await fn(e);}catch(ex){error(ex);}};
  const button=(p,label,fn,title=label)=>element("button",p,label,{type:"button",title,onclick:safe(fn)});
  function section(p,label,open=false) {
    const s=element("details",p,null,{open});
    element("summary",s,label);
    return element("div",s);
  }
  function select(p,items,value,fn) {
    const el=element("select",p);
    for (const x of items) element("option",el,x,{value:x});
    el.value=value;
    el.onchange=safe(()=>fn(el.value));
    return el;
  }
  function input(p,type,value,fn,props={}) {
    const el=element("input",p,null,{type,...props});
    if (type==="checkbox") el.checked=value;
    else el.value=value??"";
    el.onchange=safe(()=>fn(type==="checkbox"?el.checked:type==="number"&&el.value!==""?el.valueAsNumber:el.value));
    return el;
  }
  let doc,text,cm,active,assigning=false,mode="selected",schema,invalid=false,serial=0;
  let table,advanced,global,report,preview,inspector,modeButton,resolved;
  let revision=0, latestJob=null;
  const jobs=new Map();
  const originalType=widget.type;
  const workflow=()=>node.properties.semantic_workflow??={};
  const get=()=>doc.groups.find(g=>g.id===active);
  const change=fn=>{const d=clone(doc);fn(d,d.groups.find(g=>g.id===active));validate(d);cm.set(d);};
  const redraw=()=>{drawGroups();drawGlobal();};
  function stale() {revision++; if (inspector) inspector.textContent="Previous execution · stale or unverified";}
  function update(str,d) {
    const previous=doc;
    text=str;doc=d;node.__semantic=d;
    actions.change(str,d);
    stale();
    if (previous.groups!==d.groups || previous.options!==d.options) redraw();
    else if(previous.anchors.length!==d.anchors.length || advanced.parentElement.open)drawGroups();
    if (preview.parentElement.open) preview.textContent=syntax(doc,text);
  }
  function assign(point,alt) {
    if ((!assigning && !alt)||!get()) return;
    let {from,to}=cm.selection();
    if (from===to) from=to=point;
    const span=unit(text,from,to);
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
    table.replaceChildren();advanced.replaceChildren();
    if (!get()) active=doc.groups[0]?.id;
    const signed=doc.options.mode==="independent_residual" && doc.options.residual_parameterization==="signed_coefficient";
    for (const g of doc.groups) {
      const r=row(table),o=g.overrides;
      const edit=fn=>change(d=>fn(d.groups.find(x=>x.id===g.id),d));
      const count=doc.anchors.filter(a=>a.group===g.id).length;
      if (g.id===active) r.classList.add("active");
      button(r,"● "+count,()=>{active=g.id;drawGroups();},"Select "+g.name).style.color=g.color;
      input(r,"checkbox",g.enabled,v=>edit(x=>x.enabled=v),{title:"Enabled"});
      input(r,"color",g.color,v=>edit(x=>x.color=v));
      input(r,"text",g.name,v=>edit((x,d)=>{
        d.encoder.counterfactual_groups=(d.encoder.counterfactual_groups||"").split(",").map(n=>n.trim()===x.name?v:n).join(",");
        x.name=v;
      }),{style:"width:90px",title:"Group name"});
      const kind=signed?"coefficient":o.strength!=null?"strength":"gain";
      const def=signed?doc.options.residual_coefficient:kind==="strength"?doc.options.strength:
        doc.options.strength?2**doc.options.strength:doc.options.gain;
      const setValue=(k,v)=>edit(x=>{
        if(k!=="coefficient"){delete x.overrides.gain;delete x.overrides.strength;}
        if(v==="")delete x.overrides[k];else x.overrides[k]=v;
      });
      const label=element("label",r,kind);
      input(label,"number",o[kind],v=>setValue(kind,v),{step:"any",placeholder:String(def),title:"Blank inherits "+def});
      const inherited=(doc.options.stage_scope==="inherit"?"ASAG":doc.options.stage_scope)+" (inherited)";
      select(r,[inherited,...schema[1].stage_scope[0]],o.stage??inherited,v=>edit(x=>{
        if(v===inherited) delete x.overrides.stage;else x.overrides.stage=v;
      }));
      r.onclick=e=>{if(e.target===r){active=g.id;drawGroups();}};
    }
    const g=get();
    if (!g) return;
    const o=g.overrides, controls=row(advanced);
    if (!signed) {
      const gain=o.gain??(o.strength!=null?2**o.strength:doc.options.strength?2**doc.options.strength:doc.options.gain);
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
      if(k==="schedule") select(label,["",...schema[1].schedule[0]],o[k]??"",set).title="Inherit "+doc.options[k];
      else input(label,k==="blocks"?"text":"number",o[k],set,{step:"any",placeholder:String(doc.options[k])});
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
      if(d.encoder.counterfactual!=="none" && prior.length && !remaining.length)
        throw Error("Choose another counterfactual group or disable counterfactual editing before deleting this group.");
      d.groups=d.groups.filter(y=>y!==x);d.anchors=d.anchors.filter(a=>a.group!==x.id);
      d.encoder.counterfactual_groups=remaining.join(",");
    }));
    const list=section(advanced,"Assignments · "+g.name);
    for (const a of doc.anchors.filter(a=>a.group===active)) {
      const r=row(list);
      element("span",r,a.phrase??text.slice(a.from,a.to));
      select(r,a.phrase?["all","first"]:["selected","all","first"],a.mode,v=>change(d=>d.anchors.find(x=>x.id===a.id).mode=v));
      button(r,"Remove",()=>change(d=>d.anchors=d.anchors.filter(x=>x.id!==a.id)));
    }
  }
  function drawGlobal() {
    global.replaceChildren();
    const o=doc.options, residual=o.mode==="independent_residual", independent=residual&&o.budget==="independent";
    const signed=residual&&o.residual_parameterization==="signed_coefficient";
    for (const [i,fields] of schema.entries()) {
      element("b",global,i?"Guidance":"Encoding");
      const area=row(global);
      for (const [k,[type,info]] of Object.entries(fields)) {
        const local=runtime.has(k),key=i?"options":"encoder";
        const value=local?workflow()[k]??info?.default:doc[key][k];
        const label=element("label",area,k+(local?" ◇":""),{title:info?.tooltip||k});
        const set=v=>{
          if(local){workflow()[k]=v;stale();node.graph?.change?.();return;}
          change(d=>{
            d[key][k]=v;
            if(k==="gain")d.options.strength=0;
            if(k==="strength")d.options.gain=1;
          });
        };
        const el=Array.isArray(type)?select(label,type,value,set):
          input(label,type==="BOOLEAN"?"checkbox":type==="STRING"?"text":"number",value,set,
            {step:"any",...(info?.min!=null?{min:info.min,max:info.max}:{})});
        el.disabled=(["gain","strength"].includes(k)&&signed)||(k==="residual_coefficient"&&!signed)
          ||(["mass_policy","selective_route"].includes(k)&&residual)
          ||(["budget","mass_basis","residual_parameterization"].includes(k)&&!residual)
          ||(["normalization","correction_limit","projection"].includes(k)&&!independent)
          ||(k.endsWith("_retention")&&!(independent&&o.projection));
      }
    }
    element("small",global,"◇ Workflow setting · ASAG supplies execution when connected.");
  }

  function build() {
    const groups=section(main,"Semantic groups",true), bar=row(groups);
    button(bar,"+ Group",()=>change(d=>{
      let i=d.groups.length;
      while(d.groups.some(g=>g.name==="group"+(i+1))) i++;
      const g=palette(i);d.groups.push(g);active=g.id;
    }));
    button(bar,"Solo / restore",()=>change((d,x)=>{
      if (!x) return;
      if(d.solo){
        d.groups.forEach(g=>g.enabled=d.solo[g.id]??g.enabled);
        d.include_inline=d.solo.inline;delete d.solo;
      } else {
        d.solo=Object.fromEntries(d.groups.map(g=>[g.id,g.enabled]));
        d.solo.inline=d.include_inline??true;d.include_inline=false;
        d.groups.forEach(g=>g.enabled=g===x);
      }
    }));
    table=element("div",groups);
    advanced=section(groups,"Active group · overrides and assignments");
    advanced.parentElement.ontoggle=()=>{if(advanced.parentElement.open && doc)drawGroups();};
    const tools=row(main);
    modeButton=button(tools,"Edit",()=>{
      assigning=!assigning;modeButton.textContent=assigning?"Assign ✓":"Edit";
      modeButton.classList.toggle("active",assigning);
    },"Toggle assignment mode or Alt-click a word");
    select(tools,["selected","all","first"],mode,v=>mode=v);
    button(tools,"Assign selection",()=>assign(cm.selection().from,true));
    button(tools,"Undo",()=>cm.undo());button(tools,"Redo",()=>cm.redo());
    const host=element("div",main,null,{className:"prompt"});
    cm=editor(host,text,doc,update,assign);
    const search=row(main), list=element("datalist",search,null,{id:"wc"+uid()});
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
    global=section(main,"Encoding and global guidance");
    const profiles=section(main,"Profiles and comparison"), slots=row(profiles);
    const name=input(slots,"text","A",()=>{},{placeholder:"Profile name"});
    for(const slot of ["A","B","C"])button(slots,slot,()=>name.value=slot);
    button(slots,"Save profile",()=>{
      if(doc.solo)throw Error("Restore solo first.");
      if(!name.value.trim())throw Error("Name the profile.");
      const profiles=node.properties.semantic_profiles??={};
      const key="$"+name.value.trim();
      if(profiles[key]&&!confirm("Replace this profile?"))return;
      profiles[key]=clone({groups:doc.groups,options:doc.options});
      node.graph?.change?.();
    });
    button(slots,"Apply",()=>change(d=>{
      const profile=node.properties.semantic_profiles?.["$"+name.value.trim()];
      if(!profile||d.solo)throw Error("Select a saved profile and restore solo first.");
      d.options=clone(profile.options);
      for(const item of profile.groups) {
        const g=d.groups.find(g=>g.id===item.id)??d.groups.find(g=>g.name===item.name);
        if(g)Object.assign(g,clone(item),{id:g.id,name:g.name});
        else d.groups.push(clone(item));
      }
    }));
    const exports=section(main,"Export legacy syntax");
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
    preview=section(main,"Selectors and overrides");
    preview.parentElement.ontoggle=()=>{if(doc)preview.textContent=syntax(doc,text);};
    preview.style.whiteSpace="pre-wrap";
    const results=section(main,"Resolved execution · token inspector");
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
  async function load(str,data,state) {
    const ticket=++serial; revision++;latestJob=null;
    cm?.destroy();cm=null;main.replaceChildren();message.textContent="";
    node.__semantic=doc=data; text=str;widget.value=str;node.__boxError=false;
    widget.type=data?"hidden":originalType;widget.hidden=!!data;
    show(state);assigning=false;invalid=!!doc;
    toggle.textContent=doc?"Remove semantics":"Semantic mode";
    migrateButton.hidden=!!doc;
    node.setDirtyCanvas?.(true,true);
    if(!doc)return;
    if (node.size && node.setSize && (node.size[0]<590 || node.size[1]<550))
      node.setSize([Math.max(node.size[0],640),Math.max(node.size[1],600)]);
    try {
      validate(doc);
      await schemas();
      if(ticket!==serial)return;
      active=doc.groups[0]?.id;
      build();invalid=false;
    } catch(e) {if(ticket===serial)error(e);}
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
        if(selected.inputs?.some(i=>i.link!=null && (i.widget&&i.name!=="text"||i.name.startsWith("semantic_")&&i.name!=="semantic_conditioning")))
          throw Error("Review externally driven controls before import. Legacy settings retained.");
        return values(selected);
      });
      d=migrate(d,source,...pair);
      for(const k of runtime) if(k in pair[1])prefs[k]=pair[1][k];
      if(!confirm("Import these assignments? Dynamic selectors remain resolved at execution.\n"+syntax(d,source)+"\n"+JSON.stringify({...d.options,...prefs})))return;
    }
    node.properties.semantic_workflow=importing?prefs:{...prefs,...node.properties.semantic_workflow};
    await load(source,d,"Unsaved changes");
    if(doc===d&&!invalid)actions.change(source,d);
  }
  const toggle=button(header,"Semantic mode",async()=>{
    if(!doc)return start(false);
    if(invalid)return;
    if(node.outputs?.slice(1,3).some(output=>output.links?.length))
      throw Error("Disconnect the semantic selection and policy links before removing semantic mode. The downstream nodes will use their manual settings.");
    if(!confirm("Remove groups, annotations and guidance from this prompt?"))return;
    await load(text,null,"Unsaved changes");actions.change(text,null);
  });
  const migrateButton=button(header,"Import nodes",()=>start(true));
  button(header,"Retry",actions.retry);
  function ordinary() {if(!doc && widget.value!==text){text=widget.value;actions.change(text,null);}}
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
      inspector.textContent=(job.revision===revision?"Historical result":"Stale result")+" · "+detail.prompt_id+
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
  return {load,status:show,receipt,invalid:()=>invalid||!!(doc&&text!==widget.value),
    destroy(){serial++;revision++;jobs.clear();latestJob=null;cm?.destroy();cm=null;
      if(widget.callback===wrappedCallback)widget.callback=callback;
      elementInput?.removeEventListener?.("input",ordinary);api.removeEventListener("executed",executed);}};
}
