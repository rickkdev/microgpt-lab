import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {MicroGPT,Value,softmax,parseDocs} from './engine.js';
const small={nEmbd:8,nHead:2,blockSize:8};
const close=(actual,expected,tolerance=1e-6)=>assert.ok(Math.abs(actual-expected)<tolerance,`${actual} != ${expected}`);
test('autograd adds all paths for a shared value and applies ReLU',()=>{
  const a=new Value(2),b=new Value(-3),c=new Value(8),z=a.mul(b).add(c),loss=z.relu().pow(2);
  loss.backward();close(loss.data,4);close(a.grad,-12);close(b.grad,8);close(c.grad,4);
  const x=new Value(3);x.mul(x).add(x).backward();close(x.grad,7);
  const neg=new Value(-2);neg.relu().pow(2).backward();close(neg.grad,0);
  loss.backward();close(a.grad,-12);close(b.grad,8);close(c.grad,4);
  const shared=new Value(3),twice=shared.mul(shared).add(shared);
  twice.backward();twice.backward();close(shared.grad,7);
});
test('softmax is normalized and numerically stable',()=>{
  const ps=softmax([1000,1001,999]);close(ps.reduce((s,p)=>s+p,0),1);assert.ok(ps.every(Number.isFinite));assert.ok(ps[1]>ps[0]);
});
test('model shape, token IDs, causal attention and distributions are real',()=>{
  const names=fs.readFileSync(new URL('../public/names.txt',import.meta.url),'utf8');
  const model=new MicroGPT(names);assert.equal(model.params.length,4192);assert.equal(model.docs.length,32033);
  assert.deepEqual(model.tokens('emma'),[26,4,12,12,0]);
  const out=model.inspect('emma');
  out.captures.forEach((cap,pos)=>cap.attention[0].forEach(head=>{assert.equal(head.length,pos+1);close(head.reduce((s,p)=>s+p,0),1);}));
  close(out.probabilities.reduce((s,p)=>s+p.p,0),1);assert.equal(out.captures.at(-1).stages.at(-1).values.length,27);
});
test('GPT parameter gradients agree with finite differences through attention and RMSNorm',()=>{
  const model=new MicroGPT('anna',small);
  model.trainStep({learningRate:0});
  const numericLoss=()=>{
    const doc='anna',tokens=[...model.tokens(doc),model.bos];let sum=0;
    for(let pos=0;pos<tokens.length-1;pos++)sum-=Math.log(model.inspect([...doc].slice(0,pos).join('')).probabilities[tokens[pos+1]].p);
    return sum/(tokens.length-1);
  };
  for(const [key,row,col] of [['wte',0,2],['wpe',1,4],['lm_head',0,3],['layer0.attn_wq',1,2],['layer0.attn_wk',2,3],['layer0.attn_wv',3,1],['layer0.attn_wo',4,2],['layer0.mlp_fc1',7,1],['layer0.mlp_fc2',1,7]]){
    const p=model.weights[key][row][col],saved=p.data,h=1e-5;
    p.data=saved+h;const plus=numericLoss();p.data=saved-h;const minus=numericLoss();p.data=saved;
    close(p.grad,(plus-minus)/(2*h),3e-5);
  }
});
test('Adam training reduces loss on an intentionally learnable corpus',()=>{
  const model=new MicroGPT('anna',small);const losses=[];
  for(let i=0;i<70;i++)losses.push(model.trainStep().loss);
  assert.ok(losses.slice(-10).reduce((s,p)=>s+p,0)/10 < losses[0]*.45);
  assert.ok(model.params.every(p=>Number.isFinite(p.data)));assert.equal(model.step,70);
});
test('checkpoint roundtrip exactly resumes optimizer, RNG, sampling and training',()=>{
  const model=new MicroGPT('anna\nava\nana',small);for(let i=0;i<4;i++)model.trainStep();
  const loaded=MicroGPT.load(JSON.parse(JSON.stringify(model.export())));
  assert.deepEqual(loaded.inspect('an'),model.inspect('an'));
  assert.deepEqual(loaded.generate({count:5,prefix:'a'}),model.generate({count:5,prefix:'a'}));
  close(loaded.trainStep().loss,model.trainStep().loss);assert.deepEqual(loaded.export(),model.export());
});
test('rejects empty datasets, incompatible vocabulary, invalid weights and oversized prefixes',()=>{
  assert.throws(()=>parseDocs(' \n '),/non-empty/);
  const model=new MicroGPT('anna',small);assert.throws(()=>model.inspect('x'),/vocabulary/);assert.throws(()=>model.generate({prefix:'aaaaaaaa'}),/at most/);
  const saved=model.export();saved.weights.wte[0][0]=Infinity;assert.throws(()=>MicroGPT.load(saved),/weights/);
});
test('bundled starter is trained, finite and can generate from a prefix',()=>{
  const saved=JSON.parse(fs.readFileSync(new URL('../public/starter.json',import.meta.url),'utf8'));
  const model=MicroGPT.load(saved);assert.equal(model.step,1000);assert.equal(model.history.length,1000);
  assert.ok(saved.provenance.seconds>0);assert.equal(saved.provenance.device,'CPU');
  assert.ok(model.generate({prefix:'el'}).samples.every(s=>s.startsWith('el')));
});
test('long-document checkpoints remain importable and retain exact training state',()=>{
  const model=new MicroGPT('anna'.repeat(120000),small);
  for(let i=0;i<30;i++)model.trainStep();
  const json=JSON.stringify(model.export());
  assert.ok(Buffer.byteLength(json)<12e6);
  assert.ok(model.history.every(p=>p.doc.length<=small.blockSize));
  const loaded=MicroGPT.load(JSON.parse(json));
  close(loaded.trainStep().loss,model.trainStep().loss);
  assert.deepEqual(loaded.export(),model.export());
  const legacy=model.export();legacy.history=Array.from({length:3100},()=>({...legacy.history[0],doc:'anna'.repeat(100)}));
  const bounded=MicroGPT.load(legacy);
  assert.equal(bounded.history.length,3000);
  bounded.trainStep();assert.equal(bounded.history.length,3000);
  assert.ok(bounded.history.every(p=>p.doc.length<=small.blockSize));
});
