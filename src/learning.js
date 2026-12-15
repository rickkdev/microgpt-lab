export function formatScalar(n) {
  if(n!==0&&Math.abs(n)<.00001)return n.toExponential(3);
  return String(Number(n.toFixed(5)));
}

export function sampleText(summary) {
  const chars=summary?.chars||[...'abcdefghijklmnopqrstuvwxyz'];
  if([...'emma'].every(c=>chars.includes(c)))return 'emma';
  return [...(summary?.preview?.[0]||chars[0]||'')].slice(0,Math.min(12,(summary?.config.blockSize||16)-1)).join('');
}

export function lessonTokens(text,chars,blockSize) {
  text=text.trim(); // Dataset parsing strips document-edge whitespace too.
  const bos=chars.length,letters=[...text],preview=letters.slice(0,Math.max(32,blockSize+1)),omitted=letters.length-preview.length;
  const tokens=letters.length?[{label:'BOS',id:bos},...preview.map(label=>({label,id:chars.indexOf(label)})),...(!omitted?[{label:'BOS',id:bos}]:[])]:[];
  const unknowns=[];
  for(let i=0;i<letters.length&&unknowns.length<5;i++)if(!chars.includes(letters[i]))unknowns.push({label:letters[i],position:i+1,codePoint:`U+${letters[i].codePointAt(0).toString(16).toUpperCase().padStart(4,'0')}`});
  return {tokens,omitted,unknowns,invalid:unknowns.length>0,pairs:letters.length?Math.min(blockSize,letters.length+1):0,truncated:letters.length+1>blockSize};
}

export function chartDomain(history) {
  const last=history.at(-1)?.step||1;
  const min=history.length>1?history[0].step:Math.max(0,last-1);
  const max=Math.max(min+1,last);
  return {min,max,ticks:[...new Set([0,.25,.5,.75,1].map(t=>Math.round(min+t*(max-min))))]};
}

export function nearestLossPoint(points,step) {
  return points.reduce((best,p)=>!best||Math.abs(p.step-step)<Math.abs(best.step-step)?p:best,null);
}

export function clipPrefix(text,limit) {
  const chars=[...text];
  return {text:chars.slice(0,limit).join(''),hint:chars.length>limit?`Prefix clipped to ${limit} characters to fit the context window.`:''};
}

export function prefixIssue(text,summary,limit) {
  if([...text].length>limit)return `Use at most ${limit} prefix characters.`;
  const unknown=[...new Set([...text].filter(c=>!summary?.chars.includes(c)))];
  return unknown.length?`Not in this model’s vocabulary: ${unknown.map(c=>`“${c}”`).join(', ')}. Use known characters or reset with another dataset.`:'';
}
