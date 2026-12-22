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
const orders=["abc","acb","bac","bca","cab","cba"];
let fails=0,total=0;
for(const left of ["","X, "])for(const right of ["",", Y"])for(const inner of ["[light:[a:A], [b:B], [c:C]]","[light:[a:A], [skin:[b:B], [c:C]]]","[light:[skin:[a:A], [b:B]], [c:C]]"])for(const away of orders)for(const ret of orders){
const start=parse(left+inner+right);let e=start;
for(const g of away)e=swap(e,g,[]);
for(const g of ret)e=swap(e,g,captureGroup(start.text,start.doc,g));
total++;
if(JSON.stringify(shape(start))!==JSON.stringify(shape(e))&&++fails<5)console.log(start.text,inner,away,ret,shape(e))
}
console.log(fails,total)
assert.equal(fails,0);assert.equal(total,432);
