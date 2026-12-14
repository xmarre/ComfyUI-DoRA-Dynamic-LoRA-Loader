import {EditorState, StateField, StateEffect, Transaction} from "@codemirror/state";
import {EditorView, Decoration, keymap} from "@codemirror/view";
import {history, historyKeymap, defaultKeymap, invertedEffects, undo, redo, isolateHistory} from "@codemirror/commands";

const replace = StateEffect.define();
const mime = "application/x-state-box-anchors";
const uid = () => crypto.randomUUID?.()??crypto.getRandomValues(new Uint32Array(4)).join("-");
const wildcards = /__[\p{L}\p{M}\p{N}_.+*/\\-]+?__/gu;

export function unit(text, from, to = from) {
  for (const m of text.matchAll(wildcards)) {
    const end = m.index + m[0].length;
    if (from < end && to >= m.index && (to > m.index || from === to)) {
      from = Math.min(from,m.index);
      to = Math.max(to,end);
    }
  }
  if (from === to) {
    const part = new Intl.Segmenter(undefined,{granularity:"word"}).segment(text).containing(from);
    if (!part?.isWordLike) return null;
    return [part.index,part.index+part.segment.length];
  }
  const spans = new Intl.Segmenter().segment(text);
  const last = spans.containing(to-1);
  return [spans.containing(from).index,last.index+last.segment.length];
}

function remap(doc, tr) {
  const anchors = [];
  for (const a of doc.anchors) {
    if (a.phrase != null) { anchors.push(a); continue; }
    let drop = false, extend = false;
    tr.changes.iterChangedRanges((l,r,s,t) => {
      // Continue a typed replacement at its right edge until a separator or
      // complete reference. Insertion before a range always shifts the range.
      if (l===r && l===a.to && tr.isUserEvent("input.type")) {
        const before=tr.startState.sliceDoc(a.from,a.to);
        const added=tr.newDoc.sliceString(s,t);
        extend=before.startsWith("__") ? !before.endsWith("__") || before==="__"
          : /^[\p{L}\p{N}\p{M}_-]+$/u.test(added);
        if (before.startsWith("__") && /[\s,]/.test(added))extend=false;
      }
      if (l <= a.from && r >= a.to &&
          (l !== a.from || r !== a.to || s === t)) drop = true;
    });
    if (drop) continue;
    const from = tr.changes.mapPos(a.from,1), to = tr.changes.mapPos(a.to,extend?1:-1);
    if (from < to) anchors.push({...a,from,to});
  }
  return {...doc,anchors};
}

function marks(state, doc) {
  const ranges = [], text = state.doc.toString();
  const byId = new Map(doc.groups.map((g,i) => [g.id,[g,i]]));
  for (const a of doc.anchors) {
    const [g,i] = byId.get(a.group);
    const phrase = a.phrase ?? text.slice(a.from,a.to);
    if (!phrase || !/^#[\da-f]{6}$/i.test(g.color)) continue;
    const add = (from,to) => ranges.push(Decoration.mark({attributes:{
      title:g.name+" · "+a.mode+" · "+JSON.stringify(g.overrides),
      style:`background:${g.color}32;text-decoration:underline 2px ${g.color};text-underline-offset:${2+i%4*2}px;opacity:${g.enabled?1:.6}`
    }}).range(from,to));
    if (a.mode === "selected") add(a.from,a.to);
    else {
      const flags = doc.encoder.case_sensitive === false ? "giu" : "gu";
      const pattern = phrase.replace(/[.*+?^${}()|[\]\\]/g,"\\$&");
      const word = c => /[\p{L}\p{N}_]/u.test(c || "");
      for (const m of text.matchAll(new RegExp(pattern,flags))) {
        const end=m.index+m[0].length;
        if (doc.encoder.whole_word !== false &&
            ((word(phrase[0]) && word(text[m.index-1])) || (word(phrase.at(-1)) && word(text[end])))) continue;
        add(m.index,end);
        if (a.mode==="first") break;
      }
    }
  }
  return Decoration.set(ranges,true);
}

export function editor(parent,text,initial,change,assign) {
  const field = StateField.define({
    create:()=>initial,
    update(value,tr) {
      const effect=tr.effects.find(e=>e.is(replace));
      return effect ? effect.value : tr.docChanged ? remap(value,tr) : value;
    }
  });
  const decorations = StateField.define({
    create:state=>marks(state,state.field(field)),
    update:(value,tr)=>tr.docChanged || tr.effects.some(e=>e.is(replace))
      ? marks(tr.state,tr.state.field(field)) : value,
    provide:f=>EditorView.decorations.from(f)
  });
  function copy(e,view) {
    const {from,to,empty}=view.state.selection.main;
    if (empty || !e.clipboardData) return false;
    const doc=view.state.field(field);
    const anchors=doc.anchors.filter(a=>a.from>=from && a.to<=to)
      .map(a=>({...a,from:a.from-from,to:a.to-from}));
    if (!anchors.length) return false;
    e.clipboardData.setData("text/plain",view.state.sliceDoc(from,to));
    e.clipboardData.setData(mime,JSON.stringify({id:doc.id,anchors}));
    e.preventDefault();
    if (e.type==="cut") view.dispatch(view.state.replaceSelection(""));
    return true;
  }
  const view=new EditorView({parent,state:EditorState.create({doc:text,extensions:[
    field,decorations,history(),keymap.of([...historyKeymap,...defaultKeymap]),EditorView.lineWrapping,
    invertedEffects.of(tr=>tr.docChanged || tr.effects.some(e=>e.is(replace))
      ? [replace.of(tr.startState.field(field))] : []),
    EditorView.updateListener.of(u=>{
      if (u.state.field(field)!==u.startState.field(field)) change(u.state.doc.toString(),u.state.field(field));
    }),
    EditorView.domEventHandlers({
      copy,cut:copy,
      paste(e,v) {
        const raw=e.clipboardData?.getData(mime);
        if (!raw) return false;
        const str=e.clipboardData.getData("text/plain").replace(/\r\n?/g,"\n");
        let data;
        try {data=JSON.parse(raw);} catch {return false;}
        const current=v.state.field(field);
        if (data?.id!==current.id || !Array.isArray(data.anchors)) return false;
        const {from,to}=v.state.selection.main;
        const tr=v.state.update({changes:{from,to,insert:str}});
        const doc=remap(current,tr);
        doc.anchors=doc.anchors.filter(a=>a.from!==from || a.to!==from+str.length);
        for (const a of data.anchors) {
          if (current.groups.some(g=>g.id===a.group) && Number.isInteger(a.from) && Number.isInteger(a.to)
              && a.from>=0 && a.from<a.to && a.to<=str.length && ["selected","first","all"].includes(a.mode))
            doc.anchors.push({group:a.group,mode:a.mode,id:uid(),from:from+a.from,to:from+a.to});
        }
        e.preventDefault();
        v.dispatch({changes:tr.changes,selection:{anchor:from+str.length},effects:replace.of(doc),userEvent:"input.paste"});
        return true;
      },
      mouseup(e,v){
        const point=v.posAtCoords({x:e.clientX,y:e.clientY});
        if (point!=null) requestAnimationFrame(()=>{if(v.dom.isConnected) assign(point,e.altKey);});
      }
    }),
    EditorView.theme({"&":{height:"100%",fontSize:"14px"},".cm-content":{fontFamily:"inherit",lineHeight:"1.85"},
      ".cm-scroller":{overflow:"auto"},".cm-cursor":{borderLeftColor:"currentColor"}})
  ]})});
  return {
    selection:()=>view.state.selection.main,
    set:doc=>view.dispatch({effects:replace.of(doc),annotations:isolateHistory.of("full")}),
    insert:(from,to,insert)=>view.dispatch({changes:{from,to,insert},annotations:Transaction.userEvent.of("input.replace")}),
    undo:()=>undo(view), redo:()=>redo(view), destroy:()=>view.destroy()
  };
}
