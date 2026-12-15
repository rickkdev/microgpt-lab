import {MicroGPT} from './engine.js';
let model, training = false, cancel = false;
const send = (type,data={}) => postMessage({type,...data});
self.onmessage = async ({data}) => {
  const {type} = data;
  if(type==='pause'){cancel=true;return;}
  if(training){send('error',{message:'Pause training before changing the model.',running:true,request:type});return;}
  try {
    if(type==='init') {
      const saved=await fetch('/starter.json').then(r=>{if(!r.ok)throw new Error('Starter checkpoint could not be loaded.');return r.json();});
      model=MicroGPT.load(saved);send('ready',{summary:model.summary()});
    } else if(type==='reset') {
      let text=data.text;
      if(data.dataset==='names') text=await fetch('/names.txt').then(r=>r.text());
      model=new MicroGPT(text,data.config);send('ready',{summary:model.summary()});
    } else if(type==='load') {
      model=MicroGPT.load(data.checkpoint);send('ready',{summary:model.summary(),dataset:'custom',text:model.docs.join('\n')});
    } else if(type==='train') {
      if(!model)throw new Error('Load a model first.');
      training=true;cancel=false;const start=performance.now();let completed=0;
      send('training',{running:true});
      for(let i=0;i<data.steps&&!cancel;i++) {
        const point=model.trainStep({learningRate:data.learningRate,decay:1-i/data.steps});completed++;
        send('progress',{point,completed,elapsed:(performance.now()-start)/1000});
        await new Promise(resolve=>setTimeout(resolve,0));
      }
      training=false;send('trained',{summary:model.summary(),elapsed:(performance.now()-start)/1000,completed});
    } else if(type==='generate') send('samples',{...model.generate(data.options),settings:{prefix:data.options?.prefix||'',temperature:data.options?.temperature??.7}});
    else if(type==='inspect') send('inspection',{inspection:model.inspect(data.prefix,data.temperature)});
    else if(type==='export') send('checkpoint',{checkpoint:model.export()});
  } catch(error) {training=false;send('error',{message:error.message,request:type});}
};
