// Text presets for one semantic group. The functions in the first part are pure
// and address the editor's LF text in UTF-16 units.
const uid = () => crypto.randomUUID?.()??crypto.getRandomValues(new Uint32Array(4)).join("-");
const ranged = a => a.phrase==null;
const before = (text,i) => i>0 ? Array.from(text.slice(Math.max(0,i-2),i)).at(-1) : "";
const after = (text,i) => i<text.length ? String.fromCodePoint(text.codePointAt(i)) : "";
const wordChar = c => /[\p{L}\p{N}_]/u.test(c || "");
const byText = (a,b) => a.from-b.from || a.to-b.to;

function trimmed(text,a) {
  const part=text.slice(a.from,a.to);
  const from=a.from+part.length-part.trimStart().length;
  return {...a,from,to:Math.max(from,a.to-part.length+part.trimEnd().length)};
}

// Surrounding whitespace carries no assignment. Without it, every other
// annotation is outside, inside, around or partly across a group's own text.
function normalize(text,source,id) {
  const own=source.anchors.filter(a=>a.group===id&&ranged(a));
  return source.anchors.map(a=>ranged(a)&&own.some(o=>a.from<o.to&&a.to>o.from)?trimmed(text,a):{...a});
}

function normalizeFragment(f) {
  const {from:start,to:end}=trimmed(f.text,{from:0,to:f.text.length});
  return {text:f.text.slice(start,end),marks:f.marks.map(m=>trimmed(f.text,m))
    .filter(m=>m.from<m.to).map(m=>({...m,from:m.from-start,to:m.to-start}))};
}

function occupied(anchors,id) {
  const result=[];
  for(const {from,to} of anchors.filter(a=>a.group===id&&ranged(a)).sort(byText)) {
    const last=result.at(-1);
    if(last&&from<=last.to)last.to=Math.max(last.to,to);
    else result.push({from,to});
  }
  return result;
}

export function captureGroup(text,doc,id) {
  const names=new Map(doc.groups.map(g=>[g.id,g.name]));
  const anchors=normalize(text,doc,id);
  return occupied(anchors,id).map(({from,to})=>({text:text.slice(from,to),
    marks:anchors.filter(a=>ranged(a)&&a.from>=from&&a.to<=to).sort(byText)
      .map(a=>({from:a.from-from,to:a.to-from,mode:a.mode,...(a.group===id?{}:{group:names.get(a.group)})}))}));
}

// Shared memberships only count for groups that exist in this prompt.
export function signature(fragments,doc,name) {
  const names=new Set(doc.groups.map(g=>g.name));
  return JSON.stringify(fragments.map(normalizeFragment).map(f=>[f.text,[...new Set(f.marks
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
  const active=linked?(same(linked)?linked:null):(own.find(same)??null);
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
// Annotations of other groups inside the group text leave with it. Annotations
// around it stay. A partial overlap has no faithful result and is refused.
// Returns sequential text changes and the document that belongs to the result.
export function swapGroup(text,source,id,fragments,presetId) {
  const names=new Map(source.groups.map(g=>[g.name,g.id]));
  const changes=[], placed=[];
  let anchors=normalize(text,source,id);
  const own=occupied(anchors,id);
  for(const {from,to} of own) {
    const cut=anchors.find(a=>ranged(a)&&a.group!==id&&a.from<to&&a.to>from&&
      !(a.from>=from&&a.to<=to)&&!(a.from<=from&&a.to>=to));
    if(!cut)continue;
    const name=group=>source.groups.find(g=>g.id===group).name;
    throw Error(`${name(id)} text “${text.slice(from,to)}” partly overlaps the ${name(cut.group)} assignment “${
      text.slice(cut.from,cut.to)}”. Assign the same whole phrase to both groups, or remove one assignment, before switching presets.`);
  }
  fragments=fragments.map(normalizeFragment);
  const slots=(source.slots||[]).map(s=>({...s})).sort((a,b)=>a.from-b.from);
  const slotWithin=new Set(slots.filter(s=>s.group===id).flatMap(s=>s.within||[]));
  const surrounding=new Set(anchors.filter(a=>ranged(a)&&a.group!==id&&own.some(o=>a.from<o.to&&a.to>o.from)&&
    (!own.some(o=>a.from>=o.from&&a.to<=o.to)||slotWithin.has(a.id))).map(a=>a.id));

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
    anchors=anchors.filter(a=>!ranged(a)||from===to||a.from<from||a.to>to||(insert!==""&&surrounding.has(a.id)));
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
    const around=(low,high)=>anchors.filter(a=>ranged(a)&&a.from<=low&&a.to>=high&&(a.from<from||a.to>to||surrounding.has(a.id))).map(a=>a.id);
    // Never take a separator that belongs to another annotation, unless enough
    // of that annotation remains around the group text.
    const free=(a,b)=>{
      const low=Math.min(a,from), high=Math.max(b,to);
      return !anchors.some(x=>ranged(x)&&x.from<b&&x.to>a&&!(x.from<=low&&x.to>=high&&
        (text.slice(x.from,low)+text.slice(high,x.to)).trim()));
    };
    const left=text.slice(0,from).match(/[ \t]*,[ \t]*$/)?.[0]??"";
    const right=text.slice(to).match(/^[ \t]*,[ \t]*/)?.[0]??"";
    let start=from,end=to;
    if(left&&free(from-left.length,from))start-=left.length;
    else if(right&&free(to,to+right.length))end+=right.length;
    else if(/[ \t]/.test(before(text,from))&&/^($|[\s.;:!?)\]])/.test(text.slice(to))&&free(from-1,from))start--;
    const slot={group:id,from:start,before:text.slice(start,from),after:text.slice(to,end),prev:"",next:""};
    // Annotations around the text, and those that also cover the separator.
    const within=around(from,to), across=around(start,end);
    if(within.length)slot.within=within;
    if(across.length)slot.across=across;
    const index=slots.filter(s=>s.from<=from).length;
    splice(start,end,"");
    slot.prev=before(text,start);slot.next=after(text,start);
    slots.splice(index,0,slot);
  }
  function fill(slot,fragment) {
    let at=slot.from, prev=before(text,at), next=after(text,at);
    const stale=slot.prev!=null&&slot.next!=null&&!(wordChar(slot.prev)&&wordChar(slot.next))&&
      wordChar(prev)&&wordChar(next)&&(prev!==slot.prev||next!==slot.next);
    if(stale) {
      at=text.trimEnd().length;
      prev=before(text,at);next=after(text,at);
    }
    let lead=stale?"":slot.before, trail=stale?"":slot.after;
    if(stale||prev!==slot.prev||next!==slot.next) {
      const separator=slot.before||slot.after||", ";
      lead=!prev||/[\s;:([{|]/.test(prev)||/^\s*,/.test(fragment.text)?"":
        prev===","?(/\s$/.test(separator)?" ":""):
        /[.!?]/.test(prev)?" ":separator;
      trail=!next||/[\s,.;:!?)\]}|]/.test(next)||/,\s*$/.test(fragment.text)?"":separator;
    }
    splice(at,at,lead+fragment.text+trail,slot);
    slots.splice(slots.indexOf(slot),1);
    const from=at+lead.length, to=from+fragment.text.length;
    if(!stale)for(const a of anchors)if(slot.within?.includes(a.id)&&ranged(a)&&a.from<=to+trail.length&&a.to>=at) {
      const all=slot.across?.includes(a.id);
      a.from=Math.min(a.from,all?at:from);a.to=Math.max(a.to,all?to+trail.length:to);
    }
    mark(from,fragment);
  }

  const regions=[...own,...slots.filter(s=>s.group===id)]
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

// Identifies the text that vacant positions belong to. A writer that does not
// know them can change the text and leave their offsets behind.
export function textStamp(text) {
  let hash=0x811c9dc5;
  for(let i=0;i<text.length;i++)hash=Math.imul(hash^text.charCodeAt(i),0x01000193);
  return text.length.toString(36)+"-"+(hash>>>0).toString(36);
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
