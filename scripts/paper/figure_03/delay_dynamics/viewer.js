'use strict';
const $=id=>document.getElementById(id), num=(x,d=3)=>Number.isFinite(x)?x.toFixed(d):'—';
const txt=(id,v)=>$(id).textContent=v, val=id=>$(id).value;
const colors=['#006e67','#a54616','#546786'];
const times=[0,10,11,60,65,90];
let D,idx=59,bin=20;
const co=()=>val('cohort')==='primary'?'primary':'broad';
const method=k=>{let m=val('fit');if(m==='precision')return k==='still'?'occupancy':'bout';
 if(k==='still'&&['strict','empirical'].includes(m))return 'robust';return m};
const key=k=>[co(),k,method(k)].join('/');
const blind=()=>$('blind').checked;
function choose(){
 const old=val('fish');$('fish').replaceChildren();
 for(const [id,f] of Object.entries(D.fish)){
  if(val('cohort')!=='all'&&!f[co()])continue;
  if(!blind()&&val('arm')!=='All'&&f.condition!==val('arm'))continue;
  $('fish').add(new Option(id+(blind()?'':' · '+f.condition)+(f.broad?'':' · open'),id))
 }
 if([...$('fish').options].some(o=>o.value===old))$('fish').value=old;
 if(blind())$('arm').value='All'; $('arm').disabled=blind();$('reference').disabled=blind();
 document.body.classList.toggle('blind',blind());draw()
}
function axis(id,h){
 const c=$(id);const W=Math.max(270,Math.round(c.getBoundingClientRect().width)),S=2;
 c.width=W*S;c.height=h*S;c.style.height=h+'px';
 const ctx=c.getContext('2d');ctx.scale(S,S);ctx.font='11px system-ui';ctx.textBaseline='middle';
 const w=(W-57)/90,X=j=>45+(j+.5)*w;
 function line(x,y,x1,y1,color,width=1,dash=[]){
  ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.beginPath();
  ctx.moveTo(x,y);ctx.lineTo(x1,y1);ctx.stroke();ctx.setLineDash([])
 }
 function text(str,x,y,align='center',color='#385155'){
  ctx.fillStyle=color;ctx.textAlign=align;ctx.fillText(str,x,y)
 }
 for(let i=0;i<5;i++){
  const l=X(times[i]-.5),r=X(times[i+1]-.5);
  ctx.fillStyle=['#e9f1f0','#cbd7d6','#f6f7f4','#f8eadd','#faf5ee'][i];
  ctx.fillRect(l,17,r-l,h-36);
  if(r-l>26)text(['Pre','','Train','Test','Later Test'][i],(l+r)/2,8)
 }
 for(const i of (W>580?[5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,94]:[5,15,30,45,65,80,94]))text(i,X(i-5),h-8);
 return {ctx,X,w,line,text,h,end:()=>line(X(idx),17,X(idx),h-19,'#162f3d',1,[2,2])}
}
function plot(k,pop){
 const id=pop?'p'+k:k,isV=k==='vigor',B=D.curves[key(k)],i=B.pos[val('fish')]*90;
 const a=axis(id,pop?174:184),{ctx,X,w,line,text,h}=a;
 let y=[],raw=[],ref=[],std=[],colors2=pop?[colors[0],colors[1]]:[colors[isV?0:1],colors[2]];
 if(pop){
  const q=D.population[key(k)];let delta=val('compare')==='delta';
  y=(delta?q.matched:q.Delay).map(a=>a[0]);ref=delta?[]:q.Control.map(a=>a[0]);
  if(delta)std=q.matched.map(a=>[a[2],a[3]])
 }else{
  const arr=k=>B[k].slice(i,i+90);
  y=arr('estimate');raw=arr('observed');if(!blind()&&$('reference').checked)ref=arr('reference');
  if($('band').checked)std=arr('std').map((s,j)=>s===null?[null,null]:[y[j]-1.645*s,y[j]+1.645*s])
 }
 const step=isV?.1:5,lim=Math.ceil(Math.max(pop?step*1.6:step*3,...[...y,...raw,...ref,...std.flat()].filter(Number.isFinite).map(Math.abs))/step)*step;
 const Y=v=>17+(h-36)*(.5-v/(2.1*lim));
 for(const v of [-lim,-lim/2,0,lim/2,lim]){
  line(X(-.5),Y(v),X(89.5),Y(v),v?'#dce4e2':'#9aaead');
  text(+num(v,isV?2:1),38,Y(v),'right')
 }
 for(let j=0;j<std.length;j++){
  const [l,u]=std[j];if(l==null||u==null)continue;
  ctx.fillStyle=colors2[0]+'20';ctx.fillRect(X(j-.5),Y(u),w+.2,Y(l)-Y(u))
 }
 function trace(arr,color,back){
  for(let j=0;j<arr.length;j++){
   if(arr[j]==null)continue;
   if(!times.includes(j)&&arr[j-1]!=null&&!(method(k)==='raw'&&!pop)){
    const gap=!back&&!pop&&(raw[j]==null||raw[j-1]==null);
    line(X(j-1),Y(arr[j-1]),X(j),Y(arr[j]),color,back?1.35:2.1,back?[4,3]:gap?[2,3]:[])
   }else if(!pop&&method(k)!=='raw'){line(X(j)-1,Y(arr[j]),X(j)+1,Y(arr[j]),color,2)}
  }
 }
 if(method(k)==='raw'&&!pop){
  ref.forEach((v,j)=>{if(v!=null)line(X(j)-1,Y(v),X(j)+1,Y(v),colors2[1],2)})
 }else trace(ref,colors2[1],!pop);
 trace(y,colors2[0],false);
 raw.forEach((v,j)=>{if(v!=null){ctx.fillStyle='#192e3db5';ctx.beginPath();ctx.arc(X(j),Y(v),2.3,0,Math.PI*2);ctx.fill()}});
 a.end();
 const n=isV?3:2;
 if(pop){
  const q=D.population[key(k)];
  txt('p'+k+'val','CS '+(idx+5)+'   ·   '+(val('compare')==='delta'?num(y[idx],n)+'  ·  '+q.matched[idx][1]+' matched days':
      'Delay '+num(y[idx],n)+' ('+q.Delay[idx][1]+')   ·   Control '+num(ref[idx],n)+' ('+q.Control[idx][1]+')'))
 }else{
  const r=ref[idx];
  txt(k+'val','CS '+(idx+5)+'  ·  observed '+num(raw[idx],n)+'  ·  '+method(k)+' '+num(y[idx],n)+(raw[idx]==null&&y[idx]!=null?' (gap)':'')+
    (blind()||!$('reference').checked?'':r==null?'  ·  no reference':'  ·  control '+num(r,n)+' ('+B.controls[i+idx]+' fish, '+B.days[i+idx]+' days)  ·  difference '+num(y[idx]==null?null:y[idx]-r,n)))
 }
}
function swim(f){
 const a=axis('swim',85), {ctx,w,X,text}=a, s=D.w.moving_s, k=f.pos*90;
 for(let i=0;i<90;i++)for(let q=0;q<2;q++){
  const p=k+i,v=s[2*p+q],rgb=q?[5,103,98]:[66,85,131];
  ctx.fillStyle=D.t.shock_overlap_100ms[p]||D.t.movement[p]==null?'#bac1c4':'rgb('+rgb.map(t=>Math.round(250+(t-250)*Math.min(1,v/5))).join(',')+')';
  ctx.fillRect(X(i-.5),18+q*24,w+.15,22)
 }
 text('Base',38,29,'right');text('Cue',38,53,'right');a.end();
 const j=(k+idx)*2;txt('seconds','CS '+(idx+5)+'  ·  baseline '+num(s[j])+' s  ·  cue '+num(s[j+1])+' s');
 const y=(method('vigor')==='strict'?D.t.strict_raw:D.t.raw).slice(k,k+90);
 let n=(l,r)=>y.slice(l,r).filter(Number.isFinite).length;
 txt('support','Vigor measured   ·   Pre '+n(0,10)+'/10   ·   post-pairing Train '+n(11,60)+'/49   ·   early Test '+n(60,65)+'/5   ·   later Test '+n(65,90)+'/25'+(n(0,10)<3?'   ·   Fewer than three Pre measurements. Centered vigor is unavailable. Inspect the raw windows below.':''))
}
function heat(f){
 const a=axis('heat',204),{X,w,ctx,text,h}=a,row=(h-36)/40,b=D.bins,key=val('layer');
 const [limit,label]=({robust_z:[3,'Blue is slower, rust is faster. Saturation at ±3.'],swim_s:[1,'Darker means more swimming, up to 1 s.'],
  bouts:[4,'Darker means more contributing bouts, up to 4.'],dominance:[1,'Darker means one bout contributes more, up to 100%.'],
  max_z_change:[2,'Darker means a larger change after deleting one bout, up to 2 z.'],
  invalid_z_deletions:[2,'Darker means more deletions invalidate z, up to 2.']})[key];
 txt('heatlegend',label+' Grey means unavailable. Full context includes times outside the scored windows.');
 for(let j=0;j<90;j++)for(let r=0;r<40;r++){
  const p=(f.pos*90+j)*40+r,v=b[key][p],z=key==='robust_z';
  const unavailable=v==null||!b.detector_valid_nodes[p]||(key==='invalid_z_deletions'&&b.robust_z[p]==null);
  const c=z?(v<0?[38,89,158]:[178,72,24]):[5,99,94];
  ctx.fillStyle=unavailable?'#d5dbdf':'rgb('+c.map(t=>Math.round(250+(t-250)*Math.min(1,Math.abs(v)/limit))).join(',')+')';
  ctx.fillRect(X(j-.5),17+row*r,w+.3,row+.2)
 }
 for(const t of [-20,-10,0,10,20])text(t+' s',38,17+row*(t+20),'right');
 a.line(X(-.5),17+row*20,X(89.5),17+row*20,'#253b47',1);
 a.end();ctx.strokeStyle='#111';ctx.strokeRect(X(idx-.5),17+bin*row,w,row);
 let p=(f.pos*90+idx)*40+bin;
 txt('bin','CS '+(idx+5)+'  ·  '+(bin-20)+' to '+(bin-19)+' s   ·   z '+num(b.robust_z[p],2)+'   ·   '+num(b.swim_s[p])+' s swimming   ·   '+b.bouts[p]+' bouts   ·   largest share '+num(b.dominance[p],2)+'   ·   max Δz '+num(b.max_z_change[p],2)+'   ·   '+(b.robust_z[p]==null?'—':b.invalid_z_deletions[p])+' invalid deletions')
}
function tbody(id,rows){
 $(id).replaceChildren(...rows.map(row=>{let tr=document.createElement('tr');for(const x of row){let cell=document.createElement('td');cell.textContent=x;tr.append(cell)}return tr}))
}
function draw(){
 if(!D)return;
 const f=D.fish[val('fish')],p=f.pos*90+idx,t=D.t,b=D.w;
 $('trial').value=idx+5;txt('trialid','CS '+(idx+5));
 txt('info',val('fish')+'   ·   '+(blind()?'condition hidden':f.condition+'   ·   '+f.schedule)+'   ·   '+(f.primary?'primary roster':f.broad?'broader sensitivity only':f.status));
 $('charts').hidden=!f.broad;
 txt('warning',!f.broad?'No study measurements. '+(blind()?'':f.review_reason||f.status):
   !f.primary?'Outside the provisional Figure 2 cohort. '+(blind()?'':f.schedule.includes('mapping')?'Clock mapping unresolved. Diagnostic view only.':'Retained in the broader comparison only.'):'');
 if(f.broad){
  plot('vigor',false);plot('still',false);heat(f);swim(f);
  txt('state',t.shock_overlap_100ms[p]?(blind()?'Window excluded':'Unrelated US overlap · excluded from both outcomes'):t.state[p]);
  txt('trialsummary','CS '+(idx+5)+'  ·  cue minus baseline, before Pre adjustment   ·   log vigor '+num(t.raw[p])+'   ·   moving pp '+num(t.movement[p],2)+'   ·   endpoint '+num(t.endpoint_relative_ms[p]/1000,3)+' s');
  tbody('windows',[0,1].map(q=>[q?'Cue':'Baseline',...['valid_s','moving_s','eligible_s','nb','dom','eff','median','se','delete_max','delete_invalid'].map(k=>num(b[k][2*p+q],['nb','delete_invalid'].includes(k)?0:3))]));
  txt('sensitivity','Window contrast SE '+num(t.se[p])+'   ·   adjacent pairs '+num(t.block_se[p])+'   ·   max deletion change '+num(t.max_change[p])+'   ·   sign flip '+(t.sign_flip[p]===null?'—':t.sign_flip[p]?'yes':'no')+'   ·   invalid deletions '+t.invalid_delete[p]+'. Diagnostic values can be inspected even on an excluded trial.');
  tbody('epochrows',D.epochs.filter(r=>r.fish===val('fish')&&r.cohort===co()).map(r=>[r.kind,r.first_cs+'–'+(r.first_cs+(r.first_cs===65?4:9)),num(r.estimate),num(r.low),num(r.high),num(r.valid_fraction)]))
 }
 if(!blind()){plot('vigor',true);plot('still',true)}
 txt('poplabel',co()+' roster  ·  '+method('vigor')+' vigor, '+method('still')+' stillness')
}
async function start(){
 const packed=atob($('packet').textContent.trim());
 const bytes=Uint8Array.from(packed,c=>c.charCodeAt(0));
 D=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).json();
 for(const k of ['cohort','arm','blind'])$(k).onchange=choose;
 for(const k of ['fish','fit','band','reference','layer','compare'])$(k).onchange=draw;
 $('trial').oninput=e=>{idx=Number(e.target.value)-5;draw()};
 for(const [id,n] of [['prev',-1],['next',1]])$(id).onclick=()=>{let s=$('fish');s.selectedIndex=(s.selectedIndex+n+s.length)%s.length;draw()};
 for(const button of document.querySelectorAll('[data-go]'))button.onclick=()=>{
  $('cohort').value=D.fish[button.dataset.go].primary?'primary':'broad';$('arm').value='All';$('fit').value='robust';choose();
  $('fish').value=button.dataset.go;draw();$('individual').scrollIntoView()
 };
 for(const c of document.querySelectorAll('canvas')){
  function move(e){const r=c.getBoundingClientRect();const j=Math.max(0,Math.min(89,Math.floor((e.clientX-r.left-45)/(r.width-57)*90)));
   const b=c.id==='heat'?Math.max(0,Math.min(39,Math.floor((e.clientY-r.top-17)/(r.height-36)*40))):bin;
   if(idx!==j||bin!==b){idx=j;bin=b;draw()}}
  c.onpointermove=e=>{if(e.pointerType==='mouse')move(e)};c.onclick=move
 }
 window.addEventListener('resize',draw);choose();$('loading').hidden=true
}
start().catch(e=>{txt('loading','Unable to open the embedded data. Use current Edge or Chrome. '+e);console.error(e)})
