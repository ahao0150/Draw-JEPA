'use strict';
const $=id=>document.getElementById(id), canvas=$('canvas'), ctx=canvas.getContext('2d');
const icons={
 plus:'M12 4v16M4 12h16',folder:'M3 19V5h7l2 3h9v11Z M3 12h18',
 download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',upload:'M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5',
 cursor:'M5 3l15 10-8 1-4 7Z',pen:'M4 16 16 4q2-2 4 0t0 4L8 20l-5 1Z M14 6l4 4',
 eraser:'M4 16q-2-2 0-4l9-9 8 8-9 10H9Z M8 8l8 8M12 21h9',
 undo:'M9 5 3 11l6 6M4 11h10q6 0 6 7',redo:'M15 5l6 6-6 6m5-6H10q-6 0-6 7',
 image:'M3 4h18v16H3zM3 16l5-5 4 4 3-3 6 6M15 8h1',
 play:'M7 4 19 12 7 20Z',pause:'M8 5v14M16 5v14',prev:'M6 5v14m12-13-9 6 9 6Z',next:'M18 5v14M6 6l9 6-9 6Z',
 up:'M12 20V4m-7 7 7-7 7 7',down:'M12 4v16m-7-7 7 7 7-7',
 bin:'M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7M14 10v7'
};
function icon(name){
 return '<svg aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" fill="'+(name==='play'?'currentColor':'none')+'"><path d="'+icons[name]+'"/></svg>';
}
document.querySelectorAll('[data-icon]').forEach(el=>el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon)));
let doc={format:'draw-jepa/1',size:256,strokes:[]}, source='', example='', title='新画板';
let tool='pen',selected=-1,color='#203354',width=5,progress=0,playing=false,frame,drag=null;
const stack=[],future=[],colors=['#203354','#5447ed','#168bd3','#138988','#e79223','#ed6147','#e45481'];
let timer;
function notice(text,sticky=false){
 clearTimeout(timer);$('notice').hidden=false;$('notice').textContent=text;
 if(!sticky)timer=setTimeout(()=>$('notice').hidden=true,2300);
}
const snapshot=()=>({doc:structuredClone(doc),source,example,title});
function checkpoint(){stack.push(snapshot());while(stack.length>1&&(stack.length>40||stack.reduce((n,s)=>n+s.doc.strokes.length,0)>140000))stack.shift();future.length=0}
function restore(from,to){
 if(!from.length)return;
 to.push(snapshot());({doc,source,example,title}=from.pop());reset();
}
function reset(){
 $('size').max=doc.size===1024?256:128;
 selected=-1;drag=null;$('input').hidden=$('original').hidden=true;$('empty').hidden=!!source;
 if(source){$('input').src=$('original').src=source;$('input').hidden=false}
 for(let b of $('examples').children)b.classList.toggle('active',b.dataset.key===example);
 setTool(doc.strokes.length?'select':'pen');
}
let splitting=false;
function setTool(t){
 splitting=false;
 pause();tool=t;selected=-1;progress=doc.strokes.length;
 for(let item of ['pen','erase','select'])$(item).classList.toggle('active',t===item);
 canvas.style.cursor=t==='select'?'default':'crosshair';sync();
}
function selectStroke(i){
 setTool('select');selected=i;
 if(i>=0){
   const s=doc.strokes[i];color=s.color;width=s.width;brush=s.tool;second=s.color2||second;
   opacity=s.opacity??1;angle=s.angle||0;
 }
 sync();
 if(doc.strokes.length>400&&i>=0){
   const list=$('list');
   if(i*44<list.scrollTop||(i+1)*44>list.scrollTop+list.clientHeight)list.scrollTop=Math.max(0,i*44-44);
   rows(true);
 }else $('list').children[i]?.scrollIntoView({block:'nearest'});
}
const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
function portion(p,f){
 if(f>=1||p.length<2)return p;
 const result=[p[0]];
 let remain=f*p.slice(1).reduce((sum,v,i)=>sum+distance(v,p[i]),0);
 for(let i=1;i<p.length;i++){
   let a=p[i-1],b=p[i],d=distance(a,b);
   if(d>remain){result.push(a.map((n,k)=>n+(b[k]-n)*remain/d));break}
   result.push(b);remain-=d;
 }
 return result;
}
let cache=null;
function paint(c,at,mark){
 const scale=c.canvas.width/doc.size;
 c.setTransform(scale,0,0,scale,0,0);c.fillStyle='#fff';c.fillRect(0,0,doc.size,doc.size);
 c.lineCap=c.lineJoin='round';
 let start=0;
 if(playing&&mark&&doc.strokes.length>24){
   if(!cache){
     const off=document.createElement('canvas');off.width=off.height=1024;
     const target=off.getContext('2d');target.setTransform(scale,0,0,scale,0,0);
     cache={target,off,count:0};
   }
   while(cache.count<Math.floor(at)){
     const s=doc.strokes[cache.count++];drawBrush(cache.target,s,s.points,false);
   }
   c.drawImage(cache.off,0,0,doc.size,doc.size);start=cache.count;
 }
 for(let i=start;i<at;i++){
   const s=doc.strokes[i];
   const pts=filled(s.tool)?s.points:portion(s.points,at-i);
   if(filled(s.tool)&&at<i+1){
     let top=doc.size,bottom=0;
     for(let [,y] of pts){top=Math.min(top,y);bottom=Math.max(bottom,y)}
     c.save();c.beginPath();c.rect(0,top,doc.size,(bottom-top)*(at-i));c.clip();
     drawBrush(c,s,pts,false);c.restore();
   }else drawBrush(c,s,pts,mark&&i===selected);
   if(mark&&i+1>at&&!filled(s.tool)){
     c.fillStyle=s.color;c.strokeStyle='white';c.lineWidth=1;
     c.beginPath();c.arc(...pts.at(-1),3.4,0,Math.PI*2);c.fill();c.stroke()
   }
 }
}
function render(){
 paint(ctx,progress,true);
 const n=doc.strokes.length;
 $('counter').textContent=Math.ceil(progress)+' / '+n+' 笔';
 $('progress').max=n||1;$('progress').value=progress;
 $('prev').disabled=progress===0;$('next').disabled=progress===n;
 $('progress').disabled=$('play').disabled=!n;
 highlightRows();
}
function highlightRows(){
 const n=doc.strokes.length;
 for(const b of $('list').children){
   const i=Number(b.dataset.index);
   b.classList.toggle('active',i===selected||(progress<n&&i===Math.ceil(progress)-1));
   b.style.opacity=i<Math.ceil(progress)?1:.42;
 }
}
function sync(){
 const n=doc.strokes.length;
 brushPanel();
 $('correction').hidden=selected<0||filled(brush)||brush==='air';
 $('split').classList.toggle('active',splitting);
 $('join').disabled=selected<0||selected===n-1||filled(doc.strokes[selected+1]?.tool)||doc.strokes[selected+1]?.tool==='air';
 $('undo').disabled=!stack.length;$('redo').disabled=!future.length;
 $('compare').disabled=!source;$('count').textContent=n;
 $('attr').textContent=selected<0?'画笔属性':'第 '+(selected+1)+' 笔';
 $('remove').disabled=selected<0;$('up').disabled=selected<=0;$('down').disabled=selected<0||selected===n-1;
 $('size').value=width;$('value').textContent=+width.toFixed(1)+' px';$('custom').value=color;
 for(let b of $('palette').querySelectorAll('button'))b.classList.toggle('active',b.dataset.color===color);
 rows(true);
 render();
}
let rowOffset=-1;
function rows(force){
 const list=$('list'),n=doc.strokes.length,virtual=n>400;
 const first=virtual?Math.min(n-1,Math.max(0,Math.floor(list.scrollTop/44)-6)):0;
 if(!force&&rowOffset===first)return;
 rowOffset=first;
 const end=virtual?Math.min(n,first+Math.ceil(list.clientHeight/44)+14):n;
 const fragment=document.createDocumentFragment();
 for(let i=first;i<end;i++){
   const s=doc.strokes[i];
   const b=document.createElement('button');b.className='stroke';
   b.dataset.index=i;
   if(virtual&&i===first)b.style.marginTop=(44*first)+'px';
   if(virtual&&i===end-1)b.style.marginBottom=(44*(n-end))+'px';
   const swatch=graded(s.tool)?'linear-gradient(135deg,'+s.color+','+s.color2+')':s.color;
   const info=filled(s.tool)?Math.round((s.opacity??1)*100)+'%':s.width.toFixed(1)+' px';
   b.innerHTML='<em>'+String(i+1).padStart(2,'0')+'</em><svg viewBox="0 0 '+doc.size+' '+doc.size+'"><polyline points="'+s.points.join(' ')+'" fill="'+(filled(s.tool)?s.color:'none')+'" stroke="'+s.color+'" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/></svg><b style="background:'+swatch+'"></b>'+brushes[s.tool]+'<span>'+info+'</span>';
   b.onclick=()=>selectStroke(i);fragment.append(b);
 }
 list.replaceChildren(fragment);highlightRows();
}
$('list').onscroll=()=>{if(doc.strokes.length>400)rows(false)};
window.addEventListener('resize',()=>{if(doc.strokes.length>400)rows(true)});
function update(key,value){
 if(key==='color')color=value;else if(key==='width')width=value;
 if(selected>=0){checkpoint();doc.strokes[selected][key]=value;if(key==='opacity')doc.format=doc.size===1024?'draw-jepa/3':'draw-jepa/2'}
 else if(tool!=='pen'){setTool('pen');return}
 sync();
}
for(let tone of colors){
 let b=document.createElement('button');b.className='swatch';b.title=b.dataset.color=tone;
 b.style.setProperty('--tone',tone);b.style.background=tone;
 b.onclick=()=>update('color',tone);$('palette').append(b);
}
$('palette').insertAdjacentHTML('beforeend','<input id="custom" type="color" title="自定义颜色">');
$('custom').onchange=e=>update('color',e.target.value);
$('size').oninput=e=>$('value').textContent=e.target.value+' px';
$('size').onchange=e=>update('width',+e.target.value);
function edit(offset){
 if(selected<0)return;
 splitting=false;
 checkpoint();const [s]=doc.strokes.splice(selected,1);
 if(offset){selected+=offset;doc.strokes.splice(selected,0,s)}else selected=-1;
 progress=doc.strokes.length;sync();
}
$('reverse').onclick=()=>{
 checkpoint();doc.strokes[selected].points.reverse();selectStroke(selected);
};
$('join').onclick=()=>{
 const a=doc.strokes[selected],b=doc.strokes[selected+1];
 const options=[];
 for(let x of [a.points,[...a.points].reverse()]){
   for(let y of [b.points,[...b.points].reverse()])options.push({x,y,d:distance(x.at(-1),y[0])});
 }
 const {x,y,d}=options.sort((a,b)=>a.d-b.d)[0];
 if(d>15)return notice('端点距离过远，请先移动笔画或调整顺序');
 checkpoint();a.points=x.concat(d?y:y.slice(1));doc.strokes.splice(selected+1,1);selectStroke(selected);
};
$('split').onclick=()=>{
 splitting=!splitting;sync();
 if(splitting)notice('点击当前笔画上要断开的位置');
};
function cutAt(p){
 const stroke=doc.strokes[selected],q=stroke.points;
 let best=Infinity,cut,index;
 for(let i=1;i<q.length;i++){
   const [x,y]=q[i-1],dx=q[i][0]-x,dy=q[i][1]-y;
   const t=Math.min(1,Math.max(0,((p[0]-x)*dx+(p[1]-y)*dy)/(dx*dx+dy*dy||1)));
   const point=[x+t*dx,y+t*dy],d=distance(p,point);
   if(d<best){best=d;cut=point;index=i}
 }
 if(best>stroke.width/2+4||distance(cut,q[0])<.5||distance(cut,q.at(-1))<.5)return notice('请点击笔画中间');
 checkpoint();
 doc.strokes.splice(selected,1,{...stroke,points:[...q.slice(0,index),cut]},{...stroke,points:[cut,...q.slice(index)]});
 selectStroke(selected);
}
$('up').onclick=()=>edit(-1);$('down').onclick=()=>edit(1);$('remove').onclick=()=>edit(0);
$('undo').onclick=()=>restore(stack,future);$('redo').onclick=()=>restore(future,stack);
for(let id of ['pen','select','erase'])$(id).onclick=()=>setTool(id);
function coords(e){
 const r=canvas.getBoundingClientRect();
 return [e.clientX-r.left,e.clientY-r.top].map(v=>Math.round(Math.max(0,Math.min(doc.size,v/r.width*doc.size))*100)/100);
}
function hit(p){
 const scale=canvas.width/doc.size;
 for(let i=doc.strokes.length-1;i>=0;i--){
   const s=doc.strokes[i];
   if(s.tool==='air'){
     const [a,b,c,d,x,y]=airMatrix(s);
     const u=p[0]-x,v=p[1]-y;
     if(((d*u-c*v)**2+(a*v-b*u)**2)<(a*d-b*c)**2)return i;
     continue;
   }
   ctx.beginPath();ctx.moveTo(...s.points[0]);for(let q of s.points)ctx.lineTo(...q);
   ctx.lineWidth=s.width+5;
   if(filled(s.tool)?ctx.isPointInPath(p[0]*scale,p[1]*scale):ctx.isPointInStroke(p[0]*scale,p[1]*scale))return i;
 }
 return -1;
}
canvas.onpointerdown=e=>{
 if(drag||e.button!==0||e.altKey)return;
 pause();progress=doc.strokes.length;
 const p=coords(e),i=hit(p);
 if(splitting&&selected>=0){cutAt(p);return}
 if(tool==='erase'){
   if(i>=0){selected=i;edit(0)}else render();
   return;
 }
 if(tool==='select'){
   selectStroke(i);if(i<0)return;
   drag={p,id:e.pointerId,old:doc.strokes[i].points,axis:doc.strokes[i].axis};
 }else{
   checkpoint();doc.strokes.push(newStroke(p));
   drag={p,id:e.pointerId};progress=doc.strokes.length;render();
 }
 canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove=e=>{
 if(!drag||e.pointerId!==drag.id)return;
 const p=coords(e);
 if(drag.old){
   if(!drag.moved){checkpoint();drag.moved=true}
   doc.strokes[selected].points=drag.old.map(q=>q.map((v,k)=>+(v+p[k]-drag.p[k]).toFixed(2)));
   if(drag.axis)doc.strokes[selected].axis=drag.axis.map((v,k)=>v+p[k%2]-drag.p[k%2]);
 }else{
   const pts=doc.strokes.at(-1).points;
   if(brush==='air')pts[1]=p;
   else if(distance(p,pts.at(-1))>.4)pts.push(p);
 }
 render();
};
canvas.onlostpointercapture=()=>{
 if(drag&&!drag.old&&filled(brush)&&doc.strokes.at(-1).points.length<3){
   doc.strokes.pop();progress=doc.strokes.length;notice('请拖动画出填色轮廓');
 }
 drag=null;sync();
};
function pause(){cancelAnimationFrame(frame);playing=false;cache=null;$('play').innerHTML=icon('play')}
function seek(t){pause();splitting=false;selected=-1;progress=Math.max(0,Math.min(doc.strokes.length,t));sync()}
$('prev').onclick=()=>seek(Math.ceil(progress)-1);
$('next').onclick=()=>seek(Math.floor(progress)+1);
$('progress').oninput=e=>seek(+e.target.value);
$('play').onclick=()=>{
 if(playing){pause();return}
 seek(progress>=doc.strokes.length?0:progress);
 playing=true;$('play').innerHTML=icon('pause');let last=performance.now();
 function tick(now){
   let p=doc.strokes[Math.floor(progress)].points;
   const duration=doc.strokes.length>24?Math.max(.5,13000/doc.strokes.length):320+Math.min(2200,3*p.slice(1).reduce((sum,v,i)=>sum+distance(v,p[i]),0));
   progress=Math.min(doc.strokes.length,progress+Math.max(0,now-last)*parseFloat($('speed').value)/duration);
   last=now;render();if(progress>=doc.strokes.length)pause();else frame=requestAnimationFrame(tick);
 }
 frame=requestAnimationFrame(tick);
};
$('compare').onpointerdown=e=>{$('compare').setPointerCapture(e.pointerId);$('original').hidden=false};
$('compare').onlostpointercapture=()=>$('original').hidden=true;
$('new').onclick=()=>{
 brush='pen';opacity=1;angle=0;width=5;
 checkpoint();doc={format:'draw-jepa/3',size:1024,strokes:[]};source=example='';title='新画板';zoomAt(1);reset()
};
let zoom=1,panX=0,panY=0,panning;
function zoomAt(value,px=0,py=0){
 const level=Math.max(1,Math.min(8,value));
 const bound=$('paper').offsetWidth*(level-1)/2;
 const clip=x=>Math.min(bound,Math.max(-bound,x));
 panX=clip(px+(panX-px)*level/zoom);panY=clip(py+(panY-py)*level/zoom);
 zoom=level;$('paper').style.transform='translate('+panX+'px,'+panY+'px) scale('+zoom+')';
 $('fit').textContent=zoom+'×';$('smaller').disabled=zoom===1;$('larger').disabled=zoom===8;
}
$('larger').onclick=()=>zoomAt(zoom*2);
$('smaller').onclick=()=>zoomAt(zoom/2);
$('fit').onclick=()=>zoomAt(1);
$('workspace').addEventListener('wheel',e=>{
 e.preventDefault();
 const r=$('workspace').getBoundingClientRect();
 zoomAt(zoom*(e.deltaY<0?2:.5),e.clientX-r.left-r.width/2,e.clientY-r.top-r.height/2);
},{passive:false});
$('workspace').onpointerdown=e=>{
 if((e.altKey||e.button===1)&&zoom>1){
   e.preventDefault();panning=[e.clientX-panX,e.clientY-panY];$('workspace').setPointerCapture(e.pointerId)
 }
};
$('workspace').onpointermove=e=>{
 if(!panning)return;
 panX=e.clientX-panning[0];panY=e.clientY-panning[1];zoomAt(zoom);
};
$('workspace').onlostpointercapture=()=>{panning=null};
zoomAt(1);
