import test from 'node:test';
import assert from 'node:assert/strict';
import {MicroGPT} from './engine.js';

test('busy commands cannot unlock training or replace the model, and pause still works',async()=>{
  const messages=[];
  globalThis.self={};
  globalThis.postMessage=message=>messages.push(message);
  await import('./worker.js');
  const send=data=>self.onmessage({data});
  const initial=new MicroGPT('anna',{nEmbd:8,nHead:2,blockSize:8});
  await send({type:'load',checkpoint:initial.export()});
  assert.equal(messages[0].dataset,'custom');
  assert.equal(messages[0].text,'anna');
  const run=send({type:'train',steps:5,learningRate:.01});
  await send({type:'inspect',prefix:'a',temperature:.2});
  const replacement=initial.export();replacement.step=40;
  await send({type:'load',checkpoint:replacement});
  assert.ok(messages.filter(m=>m.type==='error').every(m=>m.running===true));
  assert.equal(messages.filter(m=>m.type==='error').length,2);
  await run;
  assert.equal(messages.filter(m=>m.type==='ready').length,1);
  assert.equal(messages.find(m=>m.type==='trained').summary.step,5);
  const next=send({type:'train',steps:20,learningRate:.01});
  await send({type:'pause'});await next;
  assert.equal(messages.filter(m=>m.type==='trained').at(-1).completed,1);
  delete globalThis.self;delete globalThis.postMessage;
});
