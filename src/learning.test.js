import test from 'node:test';
import assert from 'node:assert/strict';
import {formatScalar,sampleText,lessonTokens,chartDomain,nearestLossPoint,clipPrefix,prefixIssue} from './learning.js';

test('chart domain follows retained steps and uses unique integer ticks',()=>{
  assert.deepEqual(chartDomain([{step:1}]),{min:0,max:1,ticks:[0,1]});
  const domain=chartDomain([{step:3001},{step:4500},{step:6000}]);
  assert.equal(domain.min,3001);assert.equal(domain.max,6000);
  assert.equal(new Set(domain.ticks).size,domain.ticks.length);
  assert.equal(nearestLossPoint([{step:3001},{step:4500},{step:6000}],4490).step,4500);
  assert.equal(nearestLossPoint([],10),null);
});
test('tokenizer distinguishes excluded empty/unknown documents and context truncation',()=>{
  assert.deepEqual(lessonTokens('',[...'ab'],16).tokens,[]);
  assert.deepEqual(lessonTokens(' ab ',[...'ab'],16),lessonTokens('ab',[...'ab'],16));
  assert.deepEqual(lessonTokens(' \t ',[...'ab '],16).tokens,[]);
  const short=lessonTokens('aba',[...'ab'],16);
  assert.deepEqual(short.tokens.map(t=>t.id),[2,0,1,0,2]);
  assert.equal(short.pairs,4);assert.equal(short.truncated,false);
  assert.equal(lessonTokens('ax',[...'ab'],16).invalid,true);
  const long=lessonTokens('a'.repeat(16),[...'ab'],16);
  assert.equal(long.pairs,16);assert.equal(long.truncated,true);
  const pasted=lessonTokens('a'.repeat(100000),[...'ab'],16);
  assert.equal(pasted.tokens.length,33);assert.equal(pasted.omitted,99968);
  assert.equal(pasted.tokens.at(-1).label,'a');assert.equal(pasted.pairs,16);
  assert.equal(lessonTokens('a'.repeat(100000)+'?',[...'ab'],16).invalid,true);
  assert.deepEqual(lessonTokens('a'.repeat(100000)+'\u200b',[...'ab'],16).unknowns,[{label:'\u200b',position:100001,codePoint:'U+200B'}]);
  assert.equal(lessonTokens('?'.repeat(100000),[...'ab'],16).unknowns.length,5);
});
test('samples respect new vocabularies and prefix clipping counts characters, not UTF-16 units',()=>{
  const summary={chars:[...'ab'],preview:['bab'],config:{blockSize:8}};
  assert.equal(sampleText(summary),'bab');
  assert.equal(prefixIssue('x',summary,6).includes('vocabulary'),true);
  assert.equal(prefixIssue('ba',summary,6),'');
  assert.deepEqual(clipPrefix('😀😀a',2),{text:'😀😀',hint:'Prefix clipped to 2 characters to fit the context window.'});
  assert.equal(clipPrefix('ab',2).hint,'');
});
test('small losses and updates use consistent nonzero precision',()=>{
  assert.equal(formatScalar((.7*.1)**2),'0.0049');
  assert.equal(formatScalar(.7-.01*(2*.07*.1)),'0.69986');
  assert.notEqual(formatScalar(1e-8),'0');
});
