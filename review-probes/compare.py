"""Compare the preset fixtures with SLRD's structured literal resolver.

Pass the directory containing krea2_semantic.py. No tensor or guidance
operations are called. Stand-ins satisfy imports only.
"""
import sys,types,subprocess,json
sys.path.insert(0,sys.argv[1])
sys.modules['torch']=types.ModuleType('torch')
sys.modules["krea2_guidance_ops"]=types.ModuleType("krea2_guidance_ops")
import krea2_semantic as s
fixtures=open('tests/test_group_presets.mjs').read().split('for(const [text,phrase,expected,encoder] of ')[1].split(')for(const occurrences')[0]
code='''import {resolvesPhrase} from './web/semantic/group_presets.js';
let out=[];
for(const [t,p,_,enc] of '''+fixtures+''')for(const case_sensitive of [false,true])for(const whole_word of [false,true])for(const occurrences of ["first","all"])out.push([t,p,!!enc?.inline_weights,case_sensitive,whole_word,occurrences,resolvesPhrase(t,p,{...enc,case_sensitive,whole_word})]);
console.log(JSON.stringify(out))'''
rows=json.loads(subprocess.check_output(['node','--input-type=module','-e',code]))
for t,p,inline,c,w,m,v in rows:
 g,_=s.authored_groups(dict(template=t,groups=[dict(name='g',targets=[dict(mode=m,phrase=p)])]),t,None,None)
 try: a=bool(s._phrase_spans(s._nfc(s._escape_roundtrip(s.parse_inline(t).clean if inline else t)),g[0],case_sensitive=c,whole_word=w,occurrences=m))
 except s.SemanticUnsupported: a=False
 assert a==v,(t,p,c,w,m,a,v)
print(len(rows),"matched")
