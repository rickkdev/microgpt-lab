import fs from 'node:fs';
import {MicroGPT} from '../src/engine.js';
const steps=Number(process.argv[2]||1000);
const model=new MicroGPT(fs.readFileSync(new URL('../public/names.txt',import.meta.url),'utf8'));
const start=performance.now();
for(let i=0;i<steps;i++) {
  const point=model.trainStep({decay:1-i/steps});
  if(i%100===0||i===steps-1) console.log(`step ${point.step}: loss ${point.loss.toFixed(4)}, ${((performance.now()-start)/1000).toFixed(1)}s`);
}
const saved=model.export();
saved.provenance={runtime:process.version,device:'CPU',steps,seconds:(performance.now()-start)/1000,source:'https://karpathy.ai/microgpt.html',note:'JavaScript scalar-autograd port; xorshift seed 42, not Python RNG. Trained on the bundled makemore names corpus.'};
fs.writeFileSync(new URL('../public/starter.json',import.meta.url),JSON.stringify(saved));
console.log(model.generate({count:20}));
