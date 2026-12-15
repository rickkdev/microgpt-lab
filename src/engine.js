// A scalar-autograd port of Andrej Karpathy's MicroGPT. No ML dependencies.
// Original: https://karpathy.ai/microgpt.html. See THIRD_PARTY.md.
let tape = null;
export class Value {
  constructor(data, children = [], localGrads = []) {
    this.data = data;
    this.grad = 0;
    this.children = children;
    this.localGrads = localGrads;
    if (tape) tape.push(this);
  }
  add(other) {
    other = val(other);
    return new Value(this.data + other.data, [this, other], [1, 1]);
  }
  mul(other) {
    other = val(other);
    return new Value(this.data * other.data, [this, other], [other.data, this.data]);
  }
  pow(n) { return new Value(this.data ** n, [this], [n * this.data ** (n - 1)]); }
  log() { return new Value(Math.log(this.data), [this], [1 / this.data]); }
  exp() { const e = Math.exp(this.data); return new Value(e, [this], [e]); }
  relu() { return new Value(Math.max(0, this.data), [this], [this.data > 0 ? 1 : 0]); }
  backward(nodes) {
    if (!nodes) {
      const seen = new Set();
      nodes = [];
      const stack = [[this, false]];
      while (stack.length) {
        const [node, done] = stack.pop();
        if (done) { nodes.push(node); continue; }
        if (seen.has(node)) continue;
        seen.add(node); stack.push([node, true]);
        for (const child of node.children) if (!seen.has(child)) stack.push([child, false]);
      }
    }
    // Clear the whole reachable graph before seeding a new backward pass.
    // Training tapes contain new values, but their parameter children persist.
    for (const node of nodes) {
      node.grad = 0;
      for (const child of node.children) child.grad = 0;
    }
    this.grad = 1;
    for (let i = nodes.length - 1; i >= 0; i--) {
      const node = nodes[i];
      for (let j = 0; j < node.children.length; j++) node.children[j].grad += node.localGrads[j] * node.grad;
    }
  }
}
const val = x => x instanceof Value ? x : new Value(x);
const scalar = {
  add: (a, b) => val(a).add(b), mul: (a, b) => val(a).mul(b), pow: (a, b) => val(a).pow(b),
  exp: a => val(a).exp(), relu: a => val(a).relu(), data: a => val(a).data,
};
const numeric = {
  add: (a, b) => a + b, mul: (a, b) => a * b, pow: (a, b) => a ** b,
  exp: Math.exp, relu: a => Math.max(0, a), data: a => a,
};
export function softmax(xs, op = numeric) {
  const max = Math.max(...xs.map(op.data));
  const es = xs.map(x => op.exp(op.add(x, -max)));
  const sum = es.reduce(op.add, 0);
  return es.map(x => op.mul(x, op.pow(sum, -1)));
}
export class Random {
  constructor(seed = 42) { this.state = seed >>> 0 || 42; }
  next() { let x = this.state; x ^= x << 13; x ^= x >>> 17; x ^= x << 5; this.state = x >>> 0; return (this.state + 0.5) / 4294967296; }
  normal() { return Math.sqrt(-2 * Math.log(this.next())) * Math.cos(2 * Math.PI * this.next()); }
  shuffle(xs) { for (let i = xs.length - 1; i > 0; i--) { const j = Math.floor(this.next() * (i + 1)); [xs[i], xs[j]] = [xs[j], xs[i]]; } }
}
export const DEFAULT_CONFIG = {nEmbd: 16, nHead: 4, nLayer: 1, blockSize: 16, seed: 42};
export function parseDocs(text) {
  const docs = text.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  if (!docs.length) throw new Error('Add at least one non-empty line to your dataset.');
  if (text.length > 500000) throw new Error('Keep the dataset under 500,000 characters for this tiny model.');
  const chars = [...new Set([...docs.join('')])].sort();
  if (chars.length > 80) throw new Error('Use at most 80 unique characters for this tiny model.');
  return {docs, chars};
}
export class MicroGPT {
  constructor(text, config = {}) {
    this.config = {...DEFAULT_CONFIG, ...config};
    const {nEmbd: d, nHead: h, nLayer: l, blockSize: b, seed} = this.config;
    if (![8,16,24,32].includes(d) || ![1,2,4].includes(h) || d % h || ![1,2].includes(l) || ![8,16,32].includes(b)) throw new Error('Unsupported model configuration.');
    const parsed = parseDocs(text);
    this.docs = parsed.docs; this.chars = parsed.chars; this.bos = this.chars.length;
    this.rng = new Random(seed); this.rng.shuffle(this.docs);
    this.weights = {}; this.step = 0; this.history = [];
    const matrix = (name, rows, cols) => { this.weights[name] = Array.from({length: rows}, () => Array.from({length: cols}, () => new Value(this.rng.normal() * 0.08))); };
    matrix('wte', this.bos + 1, d); matrix('wpe', b, d); matrix('lm_head', this.bos + 1, d);
    for (let i = 0; i < l; i++) {
      for (const name of ['attn_wq','attn_wk','attn_wv','attn_wo']) matrix(`layer${i}.${name}`, d, d);
      matrix(`layer${i}.mlp_fc1`, d * 4, d); matrix(`layer${i}.mlp_fc2`, d, d * 4);
    }
    this.params = Object.values(this.weights).flat(2);
    this.m = new Float64Array(this.params.length); this.v = new Float64Array(this.params.length);
  }
  tokens(text) { return [this.bos, ...[...text].map(ch => { const id = this.chars.indexOf(ch); if (id < 0) throw new Error(`“${ch}” is not in this model’s vocabulary. Reset with a dataset that contains it.`); return id; })]; }
  forward(token, pos, keys, values, training = false, capture = null) {
    const op = training ? scalar : numeric;
    const {add, mul, pow, relu, data} = op;
    const {nEmbd: d, nHead: h, nLayer: layers} = this.config, hd = d / h;
    const w = name => training ? this.weights[name] : this.weights[name].map(row => row.map(v => v.data));
    const linear = (x, mat) => mat.map(row => row.reduce((s, v, i) => add(s, mul(v, x[i])), 0));
    const norm = x => { const scale = pow(add(mul(x.reduce((s,v) => add(s,mul(v,v)),0), 1 / x.length), 1e-5), -0.5); return x.map(v => mul(v,scale)); };
    const tok = w('wte')[token], position = w('wpe')[pos];
    let x = norm(tok.map((v,i) => add(v, position[i])));
    if (capture) { capture.embedding = tok.map(data); capture.position = position.map(data); capture.stages = [{name:'Token + position → RMSNorm', values:x.map(data)}]; }
    for (let li = 0; li < layers; li++) {
      const residual = x; x = norm(x);
      const q = linear(x,w(`layer${li}.attn_wq`)), k = linear(x,w(`layer${li}.attn_wk`)), v = linear(x,w(`layer${li}.attn_wv`));
      keys[li].push(k); values[li].push(v);
      const combined = [], heads = [];
      for (let head = 0; head < h; head++) {
        const start = head * hd;
        const scores = keys[li].map(ki => mul(q.slice(start,start+hd).reduce((s,v,j) => add(s,mul(v,ki[start+j])),0), 1 / Math.sqrt(hd)));
        const probs = softmax(scores,op); heads.push(probs.map(data));
        for (let j = 0; j < hd; j++) combined.push(probs.reduce((s,p,t) => add(s,mul(p,values[li][t][start+j])),0));
      }
      x = linear(combined,w(`layer${li}.attn_wo`)).map((v,i) => add(v,residual[i]));
      if (capture) { capture.attention.push(heads); capture.stages.push({name:`Layer ${li+1} · attention + residual`, values:x.map(data)}); }
      const skip = x;
      x = linear(norm(x),w(`layer${li}.mlp_fc1`)).map(relu);
      x = linear(x,w(`layer${li}.mlp_fc2`)).map((v,i) => add(v,skip[i]));
      if (capture) capture.stages.push({name:`Layer ${li+1} · MLP + residual`, values:x.map(data)});
    }
    const logits = linear(x,w('lm_head'));
    if (capture) capture.stages.push({name:'Output logits', values:logits.map(data)});
    return logits;
  }
  trainStep({learningRate = 0.01, decay = 1} = {}) {
    const doc = this.docs[this.step % this.docs.length], tokens = [...this.tokens(doc), this.bos];
    const n = Math.min(this.config.blockSize, tokens.length - 1);
    const keys = Array.from({length:this.config.nLayer},()=>[]), values = Array.from({length:this.config.nLayer},()=>[]);
    for (const p of this.params) p.grad = 0;
    tape = [];
    let loss = new Value(0);
    try {
      for (let pos = 0; pos < n; pos++) {
        const probs = softmax(this.forward(tokens[pos],pos,keys,values,true),scalar);
        loss = loss.add(probs[tokens[pos+1]].log().mul(-1 / n));
      }
      loss.backward(tape);
    } finally { tape = null; }
    if (!Number.isFinite(loss.data) || this.params.some(p => !Number.isFinite(p.grad))) throw new Error('Training became unstable. Reset and try a smaller learning rate.');
    this.step++;
    const lr = learningRate * decay;
    let gradSq = 0;
    this.params.forEach((p,i) => {
      gradSq += p.grad * p.grad;
      this.m[i] = .85 * this.m[i] + .15 * p.grad;
      this.v[i] = .99 * this.v[i] + .01 * p.grad * p.grad;
      const mh = this.m[i] / (1 - .85 ** this.step), vh = this.v[i] / (1 - .99 ** this.step);
      p.data -= lr * mh / (Math.sqrt(vh) + 1e-8);
    });
    const point = {step:this.step,loss:loss.data,lr,gradNorm:Math.sqrt(gradSq),doc:[...doc].slice(0,n).join('')};
    this.history.push(point);
    if(this.history.length>3000)this.history.shift();
    return point;
  }
  inspect(prefix = '', temperature = 1) {
    const tokens = this.tokens(prefix);
    if (tokens.length > this.config.blockSize) throw new Error(`Use at most ${this.config.blockSize-1} prefix characters.`);
    const keys = Array.from({length:this.config.nLayer},()=>[]), values = Array.from({length:this.config.nLayer},()=>[]), captures = [];
    let logits;
    tokens.forEach((token,pos) => { const cap = {attention:[]}; logits = this.forward(token,pos,keys,values,false,cap); captures.push(cap); });
    const probs = softmax(logits.map(v=>v / temperature));
    return {tokens, labels:tokens.map(t=>t===this.bos?'BOS':this.chars[t]), probabilities:probs.map((p,i)=>({token:i===this.bos?'BOS':this.chars[i],id:i,p})), captures};
  }
  generate({prefix = '', temperature = 0.7, count = 12} = {}) {
    if (temperature < .1 || temperature > 2 || count < 1 || count > 50) throw new Error('Invalid generation settings.');
    const initial = this.tokens(prefix);
    if (initial.length >= this.config.blockSize) throw new Error(`Use at most ${this.config.blockSize-2} prefix characters to leave room for generation.`);
    const samples = [], trace = [];
    for (let sample = 0; sample < count; sample++) {
      const keys = Array.from({length:this.config.nLayer},()=>[]), values = Array.from({length:this.config.nLayer},()=>[]);
      let text = prefix, logits;
      initial.forEach((token,pos)=>{ logits=this.forward(token,pos,keys,values); });
      for (let pos = initial.length-1; pos < this.config.blockSize; pos++) {
        const probs = softmax(logits.map(v=>v / temperature));
        let u = this.rng.next(), selected = probs.length-1;
        for (let i=0;i<probs.length;i++) { u-=probs[i]; if(u<=0){selected=i;break;} }
        if(sample===0) trace.push({context:text,selected:selected===this.bos?'BOS':this.chars[selected],p:probs[selected]});
        if(selected===this.bos) break;
        text+=this.chars[selected];
        if(pos+1<this.config.blockSize) logits=this.forward(selected,pos+1,keys,values);
      }
      samples.push(text);
    }
    return {samples,trace};
  }
  export() {
    return {format:'microgpt-lab-v1',config:this.config,chars:this.chars,docs:this.docs,step:this.step,history:this.history,
      weights:Object.fromEntries(Object.entries(this.weights).map(([k,mat])=>[k,mat.map(row=>row.map(p=>p.data))])),m:[...this.m],v:[...this.v],rng:this.rng.state};
  }
  static load(saved) {
    if(saved?.format!=='microgpt-lab-v1' || !Array.isArray(saved.docs) || !Array.isArray(saved.chars)) throw new Error('Choose a MicroGPT Lab checkpoint JSON file.');
    const model = new MicroGPT(saved.docs.join('\n'),saved.config);
    if(JSON.stringify(model.chars)!==JSON.stringify(saved.chars)) throw new Error('Checkpoint vocabulary does not match its dataset.');
    for(const [key,mat] of Object.entries(model.weights)) {
      const src=saved.weights?.[key];
      if(!Array.isArray(src)||src.length!==mat.length||src.some((row,i)=>!Array.isArray(row)||row.length!==mat[i].length||row.some(x=>typeof x!=='number'||!Number.isFinite(x)))) throw new Error('Invalid checkpoint weights.');
      mat.forEach((row,i)=>row.forEach((p,j)=>{p.data=src[i][j];}));
    }
    if(!Number.isInteger(saved.step)||saved.step<0||saved.step>1000000) throw new Error('Invalid checkpoint step.');
    for(const key of ['m','v']) if(!Array.isArray(saved[key])||saved[key].length!==model.params.length||saved[key].some(x=>!Number.isFinite(x)||(key==='v'&&x<0))) throw new Error('Invalid optimizer state.');
    model.docs=saved.docs; model.step=saved.step; model.history=(saved.history||[]).filter(p=>Number.isFinite(p.loss)&&Number.isInteger(p.step)).slice(-3000).map(p=>({...p,doc:[...String(p.doc||'')].slice(0,model.config.blockSize).join('')}));
    model.m=Float64Array.from(saved.m); model.v=Float64Array.from(saved.v); model.rng.state=saved.rng>>>0||42;
    return model;
  }
  summary() { return {config:this.config,chars:this.chars,bos:this.bos,step:this.step,history:this.history.slice(-3000),numParams:this.params.length,numDocs:this.docs.length,preview:this.docs.slice(0,12),longDocs:this.docs.filter(d=>[...d].length>=this.config.blockSize).length}; }
}
