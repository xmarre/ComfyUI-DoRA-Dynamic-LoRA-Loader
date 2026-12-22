import {ChangeSet, EditorState, StateField, StateEffect, Transaction} from "@codemirror/state";
import {EditorView, Decoration, keymap} from "@codemirror/view";
import {history, historyKeymap, defaultKeymap, invertedEffects, undo, redo, isolateHistory} from "@codemirror/commands";

const replace = StateEffect.define();
const mime = "application/x-state-box-anchors";
const uid = () => crypto.randomUUID?.()??crypto.getRandomValues(new Uint32Array(4)).join("-");
const wildcards = /__[\p{L}\p{M}\p{N}_.+*/\\-]+?__/gu;

export function unit(text, from, to = from) {
  const words = new Intl.Segmenter(undefined,{granularity:"word"}).segment(text);
  if (from === to) {
    // At the trailing boundary of a word, the caret may sit on whitespace or
    // punctuation. Prefer the word immediately before that boundary.
    const here = words.containing(from);
    const before = from > 0 ? words.containing(from-1) : null;
    const word = here?.isWordLike ? here : before?.isWordLike &&
      before.index + before.segment.length === from ? before : null;
    if (word) { from=word.index; to=word.index+word.segment.length; }
  } else {
    const first=words.containing(from), last=words.containing(to-1);
    if(first?.isWordLike)from=first.index;
    if(last?.isWordLike)to=last.index+last.segment.length;
  }
  for (const m of text.matchAll(wildcards)) {
    const end = m.index + m[0].length;
    if ((from < end && to >= m.index && (to > m.index || from === to)) ||
        (from===to && from===end)) {
      from = Math.min(from,m.index);
      to = Math.max(to,end);
    }
  }
  if (from === to) {
    const part = words.containing(from);
    if (!part?.isWordLike) return null;
    return [part.index,part.index+part.segment.length];
  }
  const spans = new Intl.Segmenter().segment(text);
  const last = spans.containing(to-1);
  return [spans.containing(from).index,last.index+last.segment.length];
}

const word = c => /[\p{L}\p{N}_]/u.test(c || "");
const charBefore = (d, i) => i > 0 ? Array.from(d.sliceString(Math.max(0, i - 2), i)).at(-1) : "";
const charAfter = (d, i) => i < d.length ? String.fromCodePoint(d.sliceString(i, Math.min(d.length, i + 2)).codePointAt(0)) : "";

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
  if (!doc.slots) return {...doc,anchors};
  const slots = [];
  for (const slot of doc.slots) {
    let stale = false;
    tr.changes.iterChangedRanges((l,r,s,t) => {
      if ((l < slot.from && r > slot.from) ||
          (l === 0 && r === tr.startState.doc.length && r > l) ||
          (!slot.next && l < slot.from && r === slot.from && s === t)) stale = true;
    });
    if (stale) continue;
    const from = tr.changes.mapPos(slot.from, -1);
    const p = charBefore(tr.newDoc, from), n = charAfter(tr.newDoc, from);
    if (slot.prev != null && slot.next != null &&
        ((p !== slot.prev && n !== slot.next) ||
         (!(word(slot.prev) && word(slot.next)) && word(p) && word(n) && (p !== slot.prev || n !== slot.next))))
      continue;
    slots.push({...slot, from});
  }
  if (!slots.length) {
    const {slots: _, ...rest} = doc;
    return {...rest, anchors};
  }
  return {...doc, anchors, slots};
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
  // Only moves within this editor can carry stable annotation identities.
  // Cross-editor and external drops keep the normal plain-text behaviour.
  let dragging = null;
  const view=new EditorView({parent,state:EditorState.create({doc:text,extensions:[
    field,decorations,history(),keymap.of([...historyKeymap,...defaultKeymap]),EditorView.lineWrapping,
    invertedEffects.of(tr=>tr.docChanged || tr.effects.some(e=>e.is(replace))
      ? [replace.of(tr.startState.field(field))] : []),
    EditorView.updateListener.of(u=>{
      if (u.state.field(field)!==u.startState.field(field)) change(u.state.doc.toString(),u.state.field(field));
    }),
    EditorView.domEventHandlers({
      copy,cut:copy,
      dragstart(e,v) {
        const {from,to,empty}=v.state.selection.main;
        dragging=empty?null:{from,to,state:v.state};
        return false;
      },
      dragend(){dragging=null;return false;},
      drop(e,v) {
        const drag=dragging;dragging=null;
        if(!drag||drag.state.doc!==v.state.doc||!e.dataTransfer)return false;
        const {from,to}=drag;
        const point=v.posAtCoords({x:e.clientX,y:e.clientY});
        if(point==null)return false;
        const move=e.dataTransfer.dropEffect!=="copy" && !e.ctrlKey && !e.altKey;
        const str=v.state.sliceDoc(from,to);
        if(e.dataTransfer.getData("text/plain").replace(/\r\n?/g,"\n")!==str)return false;
        e.preventDefault();
        if(point>=from&&point<=to)return true;
        const current=v.state.field(field);
        const changes=move?[{from,to,insert:""},{from:point,to:point,insert:str}]
          .sort((a,b)=>a.from-b.from):{from:point,to:point,insert:str};
        const tr=v.state.update({changes});
        const start=move&&point>to?point-(to-from):point;
        const next=remap(current,tr);
        const contained=current.anchors.filter(a=>a.from>=from&&a.to<=to);
        if(move) {
          const ids=new Set(contained.map(a=>a.id));
          next.anchors=next.anchors.filter(a=>!ids.has(a.id));
        }
        next.anchors.push(...contained.map(a=>({...a,id:move?a.id:uid(),
          from:start+a.from-from,to:start+a.to-from})));
        v.dispatch({changes:tr.changes,selection:{anchor:start,head:start+str.length},
          effects:replace.of(next),annotations:isolateHistory.of("full"),userEvent:"input.drop"});
        return true;
      },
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
    // Sequential text changes and their document form one undo step.
    apply:(changes,doc)=>view.dispatch({
      changes:changes.reduce((set,c)=>set.compose(ChangeSet.of(c,set.newLength)),ChangeSet.empty(view.state.doc.length)),
      effects:replace.of(doc),annotations:isolateHistory.of("full")}),
    insert:(from,to,insert)=>view.dispatch({changes:{from,to,insert},annotations:Transaction.userEvent.of("input.replace")}),
    undo:()=>undo(view), redo:()=>redo(view), destroy:()=>view.destroy()
  };
}
