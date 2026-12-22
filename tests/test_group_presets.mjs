import assert from "node:assert/strict";
import test from "node:test";
import {captureGroup,groupPresetClient,presetState,resolvesPhrase,swapGroup,textStamp} from "../web/semantic/group_presets.js";

const group=(id,extra={})=>({id,name:id,color:"#112233",enabled:true,overrides:{},...extra});
// "[camera:dark lens]" marks one assigned range. Nested marks share text.
function parse(template) {
  let text="";
  const anchors=[],open=[];
  for(let i=0;i<template.length;) {
    const m=template.slice(i).match(/^\[(\w+):/);
    if(m){open.push({group:m[1],from:text.length});i+=m[0].length;}
    else if(template[i]==="]"){const a=open.pop();anchors.push({id:"a"+anchors.length,mode:"selected",...a,to:text.length});i++;}
    else text+=template[i++];
  }
  const names=[...new Set(["camera","light","skin",...anchors.map(a=>a.group)])];
  return {text,doc:{version:1,id:"d",groups:names.map(n=>group(n)),anchors,encoder:{},options:{}}};
}
const shape=({text,doc})=>[text,doc.anchors.map(a=>[a.group,a.mode,a.from??a.phrase,a.to]).sort((a,b)=>JSON.stringify(a)<JSON.stringify(b)?-1:1)];
const whole=text=>[{text,marks:[{from:0,to:text.length,mode:"selected"}]}];
function swap(state,id,fragments,preset) {
  const next=swapGroup(state.text,state.doc,id,fragments,preset);
  // The sequential changes must reproduce the returned text.
  let text=state.text;
  for(const c of next.changes)text=text.slice(0,c.from)+c.insert+text.slice(c.to);
  assert.equal(text,next.text);
  for(const a of next.doc.anchors)if(a.phrase==null)assert.ok(a.from>=0&&a.from<a.to&&a.to<=next.text.length);
  let last=0;
  for(const s of next.doc.slots||[]){assert.ok(s.from>=last&&s.from<=next.text.length);last=s.from;}
  return next;
}

test("removing group text also removes one separator",()=>{
  for(const [template,expected] of [
    ["[camera:A], B, C","B, C"],["X, [camera:A], Y","X, Y"],["X, [camera:A]","X"],["[camera:A]",""],
    ["X, [camera:A], [camera:B], Y","X, Y"],["[camera:A], [camera:B]",""],["X,[camera:A],Y","X,Y"],
    ["X, [camera:A].","X."],["a woman with [camera:blue eyes] standing","a woman with standing"],
    ["([camera:A]:1.2), B","(:1.2), B"],["one\n[camera:,A, B]\n,\ntwo","one\n\n,\ntwo"],
    ["暗い[camera:照明]で","暗いで"],
  ]) assert.equal(swap(parse(template),"camera",[]).text,expected,template);
});

test("a separator inside another annotation is kept",()=>{
  const start=parse("[camera:A][light:, soft], B");
  const empty=swap(start,"camera",[]);
  assert.equal(empty.text,", soft, B");
  assert.deepEqual(empty.doc.anchors.map(a=>[a.from,a.to]),[[0,6]]);
});

test("switching presets and back restores exact text, ranges and shared memberships",()=>{
  for(const template of [
    "[camera:A], B, [camera:C], D, [camera:E]","one\n[camera:,ARRI, dark]\n,\ntwo","X, [light:[camera:A]], Y",
    "[light:dark, [camera:lens]], Y","[light:[camera:lens], dark], Y","[camera:one [camera:two]], x","a [camera:b] c [camera:d]e",
    "\n, [camera:A], Y","[camera:A],\n[camera:B],\n[camera:C]","😀[camera:A😀]😀","[camera:A] , B","暗い[camera:照明]で",
  ]) {
    const start=parse(template), saved=captureGroup(start.text,start.doc,"camera");
    for(const other of [[],whole("bright"),[...whole("p"),...whole("q")],["1","2","3","4","5"].flatMap(whole)]) {
      const away=swap(start,"camera",other,"other");
      assert.deepEqual(captureGroup(away.text,away.doc,"camera").map(f=>f.text),other.map(f=>f.text),template);
      const back=swap(swap(away,"camera",[]),"camera",saved,"p");
      if(other.length<=saved.length)assert.deepEqual(shape(back),shape(start),template+" via "+other.length);
      const direct=swap(away,"camera",saved,"p");
      if(other.length<=saved.length)assert.deepEqual(shape(direct),shape(start),template);
      assert.equal(presetState(direct.text,direct.doc,{...group("camera"),preset:"p"},
        [{id:"p",group:"camera",name:"P",fragments:saved}]).active?.id,"p",template);
    }
  }
});

test("every overlap of two groups is preserved, restored or refused",()=>{
  const text="ab, c d,e .", counts={outside:0,inside:0,around:0,refused:0};
  const ranges=[];
  for(let from=0;from<text.length;from++)for(let to=from+1;to<=text.length;to++)if(text.slice(from,to).trim())ranges.push([from,to]);
  const trim=([from,to])=>{const part=text.slice(from,to);return [from+part.length-part.trimStart().length,to-part.length+part.trimEnd().length];};
  const targets=(state,id)=>state.doc.anchors.filter(a=>a.group===id).map(a=>[a.from,a.to]);
  for(const camera of ranges)for(const light of ranges) {
    const doc={...parse("").doc,anchors:[["camera",camera],["light",light]].map(([group,[from,to]])=>({id:group,group,mode:"selected",from,to}))};
    const start={text,doc}, [a,b]=trim(camera), touching=light[0]<camera[1]&&light[1]>camera[0], [c,d]=touching?trim(light):light;
    const kind=d<=a||c>=b?"outside":c>=a&&d<=b?"inside":c<=a&&d>=b?"around":"refused";
    counts[kind]++;
    const label=JSON.stringify([text.slice(...camera),text.slice(...light),kind]);
    const saved=captureGroup(text,doc,"camera");
    for(const other of [[],whole("NEW"),[...whole("NEW"),...whole("TWO")]]) {
      if(kind==="refused") {
        const before=structuredClone(doc);
        assert.throws(()=>swapGroup(text,doc,"camera",other,"o"),/partly overlaps/,label);
        assert.deepEqual(doc,before);
        continue;
      }
      const away=swap(start,"camera",other,"o"), rest=targets(away,"light").map(([x,y])=>away.text.slice(x,y));
      if(kind==="outside")assert.deepEqual(rest,[text.slice(c,d)],label);
      if(kind==="inside")assert.deepEqual(rest,[],label);
      if(kind==="around"&&other.length)assert.deepEqual(rest,[text.slice(c,a)+other.map(f=>f.text).join(", ")+text.slice(b,d)],label);
      if(kind==="around"&&!other.length)assert.equal(rest.length,1,label);
      for(const back of [swap(away,"camera",saved,"p"),swap(swap(away,"camera",[]),"camera",saved,"p")]) {
        assert.equal(back.text,text,label);
        assert.deepEqual(targets(back,"camera"),[[a,b]],label);
        assert.deepEqual(targets(back,"light"),[[c,d]],label);
      }
    }
  }
  assert.ok(Object.values(counts).every(n=>n>100),JSON.stringify(counts));
});

test("switching both groups of nested and shared text returns to the same targets",()=>{
  for(const template of ["x, [light:soft [camera:lens] glow], y","x, [light:[camera:lens]], y","[light:[camera:lens], glow], [camera:dark]"]) {
    const start=parse(template);
    const save=(state,id)=>captureGroup(state.text,state.doc,id);
    const camera=save(start,"camera");
    // Light is saved while camera shows its alternative, then both return.
    const alternative=swap(start,"camera",whole("bright"));
    const light=save(alternative,"light");
    if(light.length) {
      let state=swap(alternative,"light",whole("sun"));
      state=swap(state,"light",light);
      state=swap(state,"camera",camera);
      assert.deepEqual(shape(state),shape(start),template);
    } else {
      let state=swap(alternative,"light",whole("sun"));
      state=swap(state,"light",[]);
      state=swap(state,"camera",camera);
      assert.deepEqual(shape(state).slice(0,2),shape(start),template);
    }
  }
});

test("a text stamp detects a change that keeps the length",()=>{
  assert.equal(textStamp("dark 😀"),textStamp("dark 😀"));
  assert.notEqual(textStamp("dark"),textStamp("park"));
  assert.notEqual(textStamp(""),textStamp("\0"));
});

test("groups can be emptied and refilled in every order",()=>{
  const permute=x=>x.length<2?[x]:x.flatMap((v,i)=>permute(x.toSpliced(i,1)).map(r=>[v,...r]));
  const ids=["camera","light","skin"];
  for(const template of ["[camera:A], [light:B], [skin:C]","[camera:A], [light:B], [camera:D], [skin:C], z","x, [skin:C], [light:B], [camera:A], [light:E]"]) {
    const start=parse(template), saved=Object.fromEntries(ids.map(id=>[id,captureGroup(start.text,start.doc,id)]));
    for(const out of permute(ids))for(const back of permute(ids)) {
      let state=start;
      for(const id of out)state=swap(state,id,[]);
      for(const id of back)state=swap(state,id,saved[id]);
      assert.deepEqual(shape(state),shape(start),template+out+back);
      assert.equal(state.doc.slots,undefined);
    }
  }
});

test("random preset switches preserve unrelated text, selectors and list syntax",()=>{
  let seed=7;
  const random=n=>(seed=(seed*1103515245+12345)&0x7fffffff)%n;
  const ids=["camera","light","skin"];
  for(let run=0;run<300;run++) {
    const items=Array.from({length:3+random(7)},(_,i)=>{const id=ids[random(4)];return id?`[${id}:${id}${i}]`:"plain"+i;});
    let state=parse(items.join(", "));
    state.doc.anchors.push({id:"dynamic",group:"camera",mode:"all",phrase:"plain"});
    const plain=items.filter(x=>x.startsWith("plain"));
    for(let step=0;step<8;step++) {
      const id=ids[random(3)], count=random(4);
      state=swap(state,id,Array.from({length:count},(_,i)=>whole(id+step+"_"+i)[0]));
      const parts=state.text?state.text.split(", "):[];
      assert.ok(parts.every(p=>/^\w+$/.test(p)),state.text);
      assert.deepEqual(parts.filter(p=>p.startsWith("plain")),plain);
      assert.equal(captureGroup(state.text,state.doc,id).length,count);
      for(const a of state.doc.anchors)if(!a.phrase)assert.ok(state.text.slice(a.from,a.to).startsWith(a.group));
      assert.ok(state.doc.anchors.some(a=>a.id==="dynamic"));
    }
  }
});

test("a group without text appends its preset",()=>{
  assert.equal(swap(parse("red hair"),"camera",whole("bright")).text,"red hair, bright");
  assert.equal(swap(parse("red hair, \n"),"camera",whole("bright")).text,"red hair, bright \n");
  assert.equal(swap(parse("A portrait."),"camera",whole("bright")).text,"A portrait. bright");
  assert.equal(swap(parse(""),"camera",whole("bright")).text,"bright");
});

test("preset state distinguishes active, edited, custom and shared text",()=>{
  const {text,doc}=parse("[light:[camera:dark]], x");
  const saved={id:"p",group:"camera",name:"Dark",fragments:captureGroup(text,doc,"camera")};
  const camera=group("camera",{preset:"p"});
  assert.deepEqual(saved.fragments[0].marks.map(m=>m.group),[undefined,"light"]);
  assert.equal(presetState(text,doc,camera,[saved]).active,saved);
  assert.equal(presetState(text,doc,group("camera"),[saved]).active,saved);
  const changed="park"+text.slice(4);
  assert.equal(presetState(changed,doc,camera,[saved]).edited,saved);
  const custom=presetState(changed,doc,group("camera"),[saved]);
  assert.equal(custom.active,null);assert.equal(custom.edited,null);
  // A membership of a group that this prompt does not have is ignored.
  const alone=parse("[camera:dark]");
  alone.doc.groups=[camera];
  assert.equal(presetState(alone.text,alone.doc,camera,[saved]).active,saved);
  assert.equal(swapGroup("",{...alone.doc,anchors:[]},"camera",saved.fragments,"p").doc.anchors.length,1);
});

test("the library client keeps the newest response and refreshes after a conflict",async()=>{
  const queue=[],calls=[];
  const api={fetchApi:(path,options)=>{calls.push([options.method||"GET",path]);return new Promise(r=>queue.push(r));}};
  const reply=(data,status=200)=>queue.shift()({ok:status<400,status,json:async()=>data});
  const settle=()=>new Promise(r=>setImmediate(r));
  const client=groupPresetClient(api);
  assert.equal(groupPresetClient(api),client);
  reply({presets:[],revision:1});await settle();
  assert.equal(client.error,"");
  const a=client.create("g","a",[]),b=client.create("g","b",[]);
  queue.reverse();
  reply({presets:["a","b"],revision:3,preset_id:"b"});await b;
  reply({presets:["a"],revision:2,preset_id:"a"});assert.equal(await a,"a");
  assert.deepEqual(client.presets,["a","b"]);
  const failed=assert.rejects(client.update({id:"x/y",revision:1},{name:"n"}),/changed/);
  reply({error:"changed"},409);await settle();
  reply({presets:["c"],revision:4});await failed;
  assert.deepEqual(client.presets,["c"]);
  assert.deepEqual(calls.at(-2),["PUT","/dora_dynamic_lora/group-presets/x%2Fy"]);
  const missing=client.refresh();
  reply(null,404);await missing;
  assert.match(client.error,/Restart ComfyUI/);
  assert.deepEqual(client.presets,["c"]);
});

test("surrounding multi-region and abutting annotations survive fragment changes cleanly",()=>{
  const text="X, A, B, Y";
  const doc={version:1,id:"d",encoder:{},options:{},groups:[group("camera"),group("light")],anchors:[
    {id:"c1",group:"camera",mode:"selected",from:3,to:4},
    {id:"c2",group:"camera",mode:"selected",from:6,to:7},
    {id:"l1",group:"light",mode:"selected",from:3,to:7},
  ]};
  const saved=captureGroup(text,doc,"camera");
  const single=swap({text,doc},"camera",whole("NEW"),"new");
  assert.deepEqual(single.doc.anchors.filter(a=>a.group==="light").map(a=>single.text.slice(a.from,a.to)),["NEW"]);
  const back=swap(single,"camera",saved,"orig");
  assert.equal(back.text,text);
  assert.deepEqual(back.doc.anchors.filter(a=>a.group==="light").map(a=>back.text.slice(a.from,a.to)),["A, B"]);

  const adjDoc={version:1,id:"d2",encoder:{},options:{},groups:[group("camera"),group("light")],anchors:[
    {id:"c1",group:"camera",mode:"selected",from:0,to:1},
    {id:"c2",group:"camera",mode:"selected",from:1,to:2},
    {id:"l1",group:"light",mode:"selected",from:0,to:2},
  ]};
  const adjSaved=captureGroup("AB",adjDoc,"camera");
  const adjSingle=swap({text:"AB",doc:adjDoc},"camera",whole("X"),"x");
  const adjBack=swap(adjSingle,"camera",adjSaved,"orig");
  assert.equal(adjBack.text,"AB");
  assert.deepEqual(adjBack.doc.anchors.filter(a=>a.group==="light").map(a=>adjBack.text.slice(a.from,a.to)),["AB"]);
});

test("edited linked preset stays linked to itself even when matching another preset text",()=>{
  const doc={version:1,id:"d",encoder:{},options:{},groups:[group("camera",{preset:"p_dark"})],
    anchors:[{id:"a1",group:"camera",mode:"selected",from:0,to:6}]};
  const lib=[
    {id:"p_dark",group:"camera",name:"Dark",fragments:whole("dark")},
    {id:"p_bright",group:"camera",name:"Bright",fragments:whole("bright")},
  ];
  const st=presetState("bright",doc,doc.groups[0],lib);
  assert.equal(st.active,null);
  assert.equal(st.edited?.id,"p_dark");
});

test("dormant enclosing identities survive fewer fragments, reload and independent edits",()=>{
  const start=parse("X, [light:[skin:[camera:A], [camera:B]], [camera:C]], [other:Y]");
  const saved=captureGroup(start.text,start.doc,"camera");
  const outer=doc=>doc.anchors.filter(a=>["light","skin"].includes(a.group));
  const empty=swap(start,"camera",[]);
  assert.deepEqual(outer(empty.doc),[]);
  const reload=JSON.parse(JSON.stringify(empty));
  const changed=swap(reload,"other",whole("Z"));
  const one=swap(changed,"camera",whole("N"));
  assert.deepEqual(outer(one.doc).map(a=>one.text.slice(a.from,a.to)),["N","N"]);
  const back=swap(swap(one,"camera",[]),"camera",saved);
  assert.equal(back.text,start.text.replace("Y","Z"));
  assert.deepEqual(outer(back.doc),outer(start.doc));
  assert.equal(back.doc.slots,undefined);
  assert.deepEqual(empty,reload);
});

test("shared enclosures recover from either end without taking external separators",()=>{
  for(const left of ["","X, "])for(const right of ["",", Y"])
    for(const first of ["camera","skin"])for(const restore of ["camera","skin"]) {
      const start=parse(left+"[light:[other:[camera:A], [skin:B]]]"+right);
      const other=id=>id==="camera"?"skin":"camera";
      const cap=id=>captureGroup(start.text,start.doc,id);
      const empty=swap(swap(start,first,[]),other(first),[]);
      assert.equal(empty.doc.anchors.length,0,JSON.stringify([left,right,first,empty]));
      const back=swap(swap(empty,restore,cap(restore)),other(restore),cap(other(restore)));
      assert.deepEqual(shape(back),shape(start));
      for(const a of start.doc.anchors.filter(a=>["light","other"].includes(a.group)))
        assert.deepEqual(back.doc.anchors.find(x=>x.id===a.id),a);
    }
});

test("first and all literal selectors follow NFC, Python casing and whole words",()=>{
  for(const [text,phrase,expected,encoder] of [
    ["cafe\u0301","café",true],["é","e",false],["x\u0301","x",true],
    ["𐐀red","red",false],["red𐐀","red",false],["x𐐀","𐐀",false],
    ["red_blue","red",false],["a²","a",false],["red2","red",true,{whole_word:false}],
    ["red-blue","blue",true],["l'été","été",true],["(red)","\\(red\\)",true],
    ["xA-A-A","A-A",true],["red   sky","red sky",false],["red\tsky","red\tsky",true],
    ["(red:1.5@color) sky","red sky",true,{inline_weights:true}],
    ["(red:1.5@color) sky","color",false,{inline_weights:true}],
    ["red\\: sky","red: sky",true,{inline_weights:true}],
    ["red"," red ",false],[".[]$",".[]$",true],["redder red red","red",true],
    ["İ","i",true,{case_sensitive:false}],["ı","I",true,{case_sensitive:false}],
    ["ſ","S",true,{case_sensitive:false}],["ß","ss",false,{case_sensitive:false}],
    ["ﬅ","ﬆ",true,{case_sensitive:false}],["RED","red",false]
  ])for(const occurrences of ["first","all"])
    assert.equal(resolvesPhrase(text,phrase,{...encoder,occurrences}),expected,JSON.stringify([text,phrase]));
});

test("wildcard reference keys ignore literal case and path separators",()=>{
  assert.equal(resolvesPhrase("x__Light/Soft__y","__light\\soft__"),true);
  assert.equal(resolvesPhrase("__light/soft__","__light__"),false);
});
