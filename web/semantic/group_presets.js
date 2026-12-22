// Text presets for one semantic group. The functions in the first part are pure
// and address the editor's LF text in UTF-16 units.
const uid = () => crypto.randomUUID?.()??crypto.getRandomValues(new Uint32Array(4)).join("-");
const ranged = a => a.phrase==null;
const before = (text,i) => i>0 ? Array.from(text.slice(Math.max(0,i-2),i)).at(-1) : "";
const after = (text,i) => i<text.length ? String.fromCodePoint(text.codePointAt(i)) : "";
const byText = (a,b) => a.from-b.from || a.to-b.to;

function occupied(doc,id) {
  const result=[];
  for(const {from,to} of doc.anchors.filter(a=>a.group===id&&ranged(a)).sort(byText)) {
    const last=result.at(-1);
    if(last&&from<last.to)last.to=Math.max(last.to,to);
    else result.push({from,to});
  }
  return result;
}

export function captureGroup(text,doc,id) {
  const names=new Map(doc.groups.map(g=>[g.id,g.name]));
  return occupied(doc,id).map(({from,to})=>({text:text.slice(from,to),
    marks:doc.anchors.filter(a=>ranged(a)&&a.from>=from&&a.to<=to).sort(byText)
      .map(a=>({from:a.from-from,to:a.to-from,mode:a.mode,...(a.group===id?{}:{group:names.get(a.group)})}))}));
}

// Shared memberships only count for groups that exist in this prompt.
function signature(fragments,doc,name) {
  const names=new Set(doc.groups.map(g=>g.name));
  return JSON.stringify(fragments.map(f=>[f.text,[...new Set(f.marks
    .filter(m=>m.group==null||names.has(m.group))
    .map(m=>JSON.stringify([m.from,m.to,m.mode,m.group===name?"":m.group??""])))].sort()]));
}

export function presetState(text,doc,group,library) {
  const own=library.filter(p=>p.group===group.name).sort((a,b)=>a.name.localeCompare(b.name));
  const linked=library.find(p=>p.id===group.preset);
  const current=captureGroup(text,doc,group.id);
  if(!current.length)return {own,current,active:null,edited:null};
  const key=signature(current,doc,group.name);
  const same=p=>signature(p.fragments,doc,group.name)===key;
  const active=linked&&same(linked)?linked:own.find(same)??null;
  return {own,current,active,edited:active?null:linked??null};
}

function join(fragments) {
  const [first,...rest]=fragments;
  const result={text:first.text,marks:[...first.marks]};
  for(const f of rest) {
    result.text+=/,\s*$/.test(result.text)||/^\s*,/.test(f.text)?" ":", ";
    const offset=result.text.length;
    result.text+=f.text;
    result.marks.push(...f.marks.map(m=>({...m,from:m.from+offset,to:m.to+offset})));
  }
  return result;
}

// Replace the text of one group. An empty fragment list removes it. Removed
// ranges leave vacant slots, so a later preset returns to the same places.
// Returns sequential text changes and the document that belongs to the result.
export function swapGroup(text,source,id,fragments,presetId) {
  const names=new Map(source.groups.map(g=>[g.name,g.id]));
  const changes=[], placed=[];
  let anchors=source.anchors.map(a=>({...a}));
  const slots=(source.slots||[]).map(s=>({...s})).sort((a,b)=>a.from-b.from);

  function splice(from,to,insert,slot=null) {
    changes.push({from,to,insert});
    text=text.slice(0,from)+insert+text.slice(to);
    const end=from+insert.length, shift=end-to, index=slots.indexOf(slot);
    const move=a=>{
      if(a.from>=to)a.from+=shift;
      else if(a.from>from)a.from=end;
      if(a.to>=to&&a.to>from)a.to+=shift;
      else if(a.to>from)a.to=from;
    };
    anchors=anchors.filter(a=>!ranged(a)||from===to||a.from<from||a.to>to);
    for(const a of anchors)if(ranged(a))move(a);
    for(const p of placed)move(p);
    slots.forEach((s,i)=>{
      if(s===slot)return;
      if(from===to){if(s.from>from||s.from===from&&i>index)s.from+=shift;}
      else if(s.from>=to)s.from+=shift;
      else if(s.from>from)s.from=end;
    });
  }
  function mark(from,fragment) {
    const seen=new Set();
    for(const m of fragment.marks) {
      const group=m.group==null?id:names.get(m.group);
      const key=JSON.stringify([m.from,m.to,m.mode,group]);
      if(!group||seen.has(key))continue;
      seen.add(key);
      placed.push({id:uid(),group,mode:m.mode,from:from+m.from,to:from+m.to});
    }
  }
  function vacate({from,to}) {
    const within=anchors.filter(a=>ranged(a)&&a.from<=from&&a.to>=to&&(a.from<from||a.to>to)).map(a=>a.id);
    // Never take a separator that belongs to another annotation.
    const free=(a,b)=>!anchors.some(x=>ranged(x)&&x.from<b&&x.to>a&&!(x.from<=Math.min(a,from)&&x.to>=Math.max(b,to)));
    const left=text.slice(0,from).match(/[ \t]*,[ \t]*$/)?.[0]??"";
    const right=text.slice(to).match(/^[ \t]*,[ \t]*/)?.[0]??"";
    let start=from,end=to;
    if(left&&free(from-left.length,from))start-=left.length;
    else if(right&&free(to,to+right.length))end+=right.length;
    else if(/[ \t]/.test(before(text,from))&&/^($|[\s.;:!?)\]])/.test(text.slice(to))&&free(from-1,from))start--;
    const slot={group:id,from:start,before:text.slice(start,from),after:text.slice(to,end),prev:"",next:""};
    if(within.length)slot.within=within;
    const index=slots.filter(s=>s.from<=from).length;
    splice(start,end,"");
    slot.prev=before(text,start);slot.next=after(text,start);
    slots.splice(index,0,slot);
  }
  function fill(slot,fragment) {
    const at=slot.from, prev=before(text,at), next=after(text,at);
    let lead=slot.before, trail=slot.after;
    if(prev!==slot.prev||next!==slot.next) {
      const separator=slot.before||slot.after||", ";
      lead=!prev||/[\s;:([{|]/.test(prev)||/^\s*,/.test(fragment.text)?"":
        prev===","?(/\s$/.test(separator)?" ":""):
        /[.!?]/.test(prev)?" ":separator;
      trail=!next||/[\s,.;:!?)\]}|]/.test(next)||/,\s*$/.test(fragment.text)?"":separator;
    }
    splice(at,at,lead+fragment.text+trail,slot);
    slots.splice(slots.indexOf(slot),1);
    const from=at+lead.length, to=from+fragment.text.length;
    for(const a of anchors)if(slot.within?.includes(a.id)&&ranged(a)&&a.from<=to+trail.length&&a.to>=at) {
      a.from=Math.min(a.from,from);a.to=Math.max(a.to,to);
    }
    mark(from,fragment);
  }

  const regions=[...occupied(source,id),...slots.filter(s=>s.group===id)]
    .sort((a,b)=>a.from-b.from||("to" in a)-("to" in b));
  if(!regions.length&&fragments.length) {
    const slot={group:id,from:text.trimEnd().length,before:"",after:"",prev:null,next:null};
    slots.splice(slots.filter(s=>s.from<=slot.from).length,0,slot);
    regions.push(slot);
  }
  const content=fragments.length>regions.length?
    [...fragments.slice(0,regions.length-1),join(fragments.slice(regions.length-1))]:fragments;
  for(let i=regions.length-1;i>=0;i--) {
    const region=regions[i];
    if(!("to" in region))continue;
    if(i<content.length) {
      splice(region.from,region.to,content[i].text);
      mark(region.from,content[i]);
    } else vacate(region);
  }
  regions.forEach((region,i)=>{if(!("to" in region)&&i<content.length)fill(region,content[i]);});

  const doc={...source,
    groups:source.groups.map(g=>{
      if(g.id!==id)return g;
      const {preset:_,...rest}=g;
      return presetId?{...rest,preset:presetId}:rest;
    }),
    anchors:[...anchors.filter(a=>!ranged(a)||text.slice(a.from,a.to).trim()),...placed.sort(byText)]};
  if(slots.length)doc.slots=slots;
  else delete doc.slots;
  return {text,doc,changes};
}

// One library per page and API connection. Every open Text Box shows the same list.
const clients=new WeakMap();
export function groupPresetClient(api) {
  if(clients.has(api))return clients.get(api);
  const listeners=new Set();
  const client={presets:[],revision:-1,error:"Loading presets…",subscribe(fn){listeners.add(fn);return ()=>listeners.delete(fn);}};
  const notify=()=>{for(const fn of [...listeners])fn();};
  async function request(path="",method="GET",body) {
    const response=await api.fetchApi("/dora_dynamic_lora/group-presets"+path,
      method==="GET"?{cache:"no-store"}:{method,headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    let data=null;
    try{data=await response.json();}catch{/* Reported below. */}
    if(!response.ok||!Array.isArray(data?.presets))
      throw Object.assign(Error(data?.error||"Group presets are unavailable. Restart ComfyUI after updating this extension."),{status:response.status});
    // Responses can arrive out of order. Keep the newest library.
    if(data.revision>client.revision||client.error&&data.revision===client.revision) {
      client.presets=data.presets;client.revision=data.revision;client.error="";
      notify();
    }
    return data;
  }
  client.refresh=async()=>{
    try{await request();}
    catch(e){if(client.error!==e.message){client.error=e.message;notify();}}
  };
  const write=async(...args)=>{
    try{return await request(...args);}
    catch(e){if(e.status===409||e.status===404)await client.refresh();throw e;}
  };
  client.create=async(group,name,fragments)=>(await write("","POST",{group,name,fragments})).preset_id;
  client.update=(preset,changes)=>write("/"+encodeURIComponent(preset.id),"PUT",{...changes,expected_revision:preset.revision});
  client.remove=preset=>write("/"+encodeURIComponent(preset.id),"DELETE",{expected_revision:preset.revision});
  clients.set(api,client);
  // Another browser tab may have changed the library.
  globalThis.window?.addEventListener?.("focus",()=>client.refresh());
  client.refresh();
  return client;
}
