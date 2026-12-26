'use strict';
const brushes={pen:'圆笔',marker:'马克笔',soft:'柔边笔',gradient:'渐变笔',fill:'平涂',linear:'线性渐变',radial:'径向渐变',air:'羽化笔'};
const filled=t=>['fill','linear','radial'].includes(t);
const graded=t=>['gradient','linear','radial'].includes(t);
let brush='pen',second='#ffb858',opacity=1,angle=0;
function axis(s){
 if(s.axis)return s.axis;
 let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;
 for(let [x,y] of s.points){
   minX=Math.min(x,minX);minY=Math.min(y,minY);maxX=Math.max(x,maxX);maxY=Math.max(y,maxY);
 }
 const x=(minX+maxX)/2,y=(minY+maxY)/2;
 if(s.tool==='radial')return [x,y,x+Math.max(maxX-minX,maxY-minY,1)/2,y];
 let a=s.points[0],b=s.points.at(-1);
 if(s.tool!=='gradient'||distance(a,b)<.1){a=[minX,minY];b=[maxX,maxY]}
 if(distance(a,b)<.1)b=[a[0]+1,a[1]];
 return turn([...a,...b],s.angle||0);
}
function turn([x,y,u,v],deg){
 const c=Math.cos(deg*Math.PI/180),sn=Math.sin(deg*Math.PI/180),dx=(u-x)/2,dy=(v-y)/2;
 const a=c*dx-sn*dy,b=sn*dx+c*dy;
 return [x+dx-a,y+dy-b,x+dx+a,y+dy+b];
}
function passes(s){
 return s.tool==='soft'?Array.from({length:8},(_,i)=>[s.width*(8-i)/8,.13]):[[s.width,1]];
}
function airMatrix(s,p=s.points){
 const [x,y]=p[0], [u,v]=p.at(-1);
 const a=u===x&&v===y?s.width/2:u-x,b=v-y,q=s.width/2/Math.max(.01,Math.hypot(a,b));
 return [a,b,-b*q,a*q,x,y];
}
function drawBrush(c,s,p,highlight){
 if(s.tool==='air'){
   c.save();c.transform(...airMatrix(s,p));c.globalAlpha=s.opacity??1;
   const g=c.createRadialGradient(0,0,0,0,0,1);
   g.addColorStop(s.core,s.color);g.addColorStop(1,s.color+'00');
   c.fillStyle=g;c.fillRect(-1,-1,2,2);
   if(highlight){
     c.globalAlpha=1;c.strokeStyle='#5942f5';c.lineWidth=1/s.width;
     c.beginPath();c.arc(0,0,1,0,Math.PI*2);c.stroke();
   }
   c.restore();return;
 }
 c.save();c.beginPath();c.moveTo(...p[0]);for(const q of p)c.lineTo(...q);
 if(filled(s.tool))c.closePath();
 c.lineCap=s.tool==='marker'?'square':'round';c.lineJoin='round';
 let ink=s.color;
 if(graded(s.tool)){
   let [x,y,u,v]=axis(s);
   ink=s.tool==='radial'?c.createRadialGradient(x,y,0,x,y,Math.max(.01,Math.hypot(u-x,v-y))):c.createLinearGradient(x,y,u,v);
   ink.addColorStop(0,s.color);ink.addColorStop(1,s.color2);
 }
 for(const [w,k] of passes(s)){
   c.globalAlpha=(s.opacity??1)*k;c.lineWidth=w;c.fillStyle=c.strokeStyle=ink;
   if(filled(s.tool))c.fill();else c.stroke();
 }
 if(highlight){
   c.globalAlpha=1;c.lineWidth=1.4;c.strokeStyle='white';c.stroke();c.setLineDash([3,3]);c.strokeStyle='#5840f2';c.stroke();
 }
 c.restore();
}
function svgDocument(doc){
 let defs='',body='';
 doc.strokes.forEach((s,i)=>{
   if(s.tool==='air'){
     defs+='<radialGradient id="g'+i+'"><stop offset="'+s.core+'" stop-color="'+s.color+'"/><stop offset="1" stop-color="'+s.color+'" stop-opacity="0"/></radialGradient>';
     body+='<circle r="1" transform="matrix('+airMatrix(s).map(v=>+v.toFixed(4)).join(' ')+')" fill="url(#g'+i+')" opacity="'+(s.opacity??1)+'"/>';
     return;
   }
   const points=s.points.length===1?[s.points[0],s.points[0]]:s.points;
   let d='M'+points.join(' L'),ink=s.color;
   if(graded(s.tool)){
     const [x,y,u,v]=axis(s),rad=s.tool==='radial',tag=rad?'radialGradient':'linearGradient';
     const dims=rad?'cx="'+x+'" cy="'+y+'" r="'+Math.max(.01,Math.hypot(u-x,v-y))+'"':'x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'"';
     defs+='<'+tag+' id="g'+i+'" gradientUnits="userSpaceOnUse" '+dims+'><stop stop-color="'+ink+'"/><stop offset="1" stop-color="'+s.color2+'"/></'+tag+'>';
     ink='url(#g'+i+')';
   }
   for(const [w,k] of passes(s)){
     const attr=filled(s.tool)?'fill="'+ink+'"':'fill="none" stroke="'+ink+'" stroke-width="'+w+'" stroke-linecap="'+(s.tool==='marker'?'square':'round')+'"';
     body+='<path d="'+d+(filled(s.tool)?'Z':'')+'" '+attr+' opacity="'+((s.opacity??1)*k)+'"/>';
   }
 });
 return '<svg xmlns="http://www.w3.org/2000/svg" width="'+doc.size+'" height="'+doc.size+'" viewBox="0 0 '+doc.size+' '+doc.size+'" stroke-linejoin="round"><defs>'+defs+'</defs>'+body+'</svg>';
}
function configureBrush(){
 for(let [key,label] of Object.entries(brushes)){
   const b=document.createElement('button');
   b.dataset.brush=key;b.textContent=label;
   b.onclick=()=>{
     const s=doc.strokes[selected];
     if(s&&filled(key)&&s.points.length<3)return notice('填色需要至少三个坐标点');
     brush=key;angle=0;
     if(s){
       checkpoint();s.tool=key;delete s.axis;delete s.angle;
       if(key==='air'){s.core=.12;s.points=[s.points[0],s.points.at(-1)]}
       else delete s.core;
       if(graded(key))s.color2=second;else delete s.color2;
       doc.format=doc.size===1024?'draw-jepa/3':'draw-jepa/2';sync();
     }else{
       if(key==='air'){width=28;opacity=1}
       if(key==='marker'){width=16;opacity=.55}
       if(key==='soft'){width=28;opacity=.75}
       if(key==='pen'){width=5;opacity=1}
       if(key==='gradient'){width=12;opacity=1}
       if(filled(key))opacity=1;
       setTool('pen');
     }
   };
   $('brushes').append(b);
 }
 $('second').onchange=e=>{second=e.target.value;update('color2',second)};
 $('alpha').oninput=e=>$('opacity').textContent=e.target.value+'%';
 $('alpha').onchange=e=>{opacity=+e.target.value/100;update('opacity',opacity)};
 $('rotate').onclick=()=>{
   if(selected<0){angle=(angle+45)%360;notice('渐变轴旋转 '+angle+'°')}
   else {checkpoint();let s=doc.strokes[selected];s.axis=turn(axis(s),45)}
   sync();
 };
}
function brushPanel(){
 for(let b of $('brushes').children)b.classList.toggle('active',b.dataset.brush===brush);
 $('blend').hidden=!graded(brush);$('second').value=second;
 $('widthLine').hidden=filled(brush);
 $('rotate').hidden=brush==='radial';
 $('ramp').style.background=brush==='radial'?'radial-gradient('+color+','+second+')':'linear-gradient(90deg,'+color+','+second+')';
 $('alpha').value=Math.round(opacity*100);$('opacity').textContent=$('alpha').value+'%';
 const models={split:'分离模型 · 第八阶段',joint:'联合模型 · 第七阶段',world:'世界模型 · 第六阶段',plan:'笔触规划 · 第五阶段',adapted:'高清适配 · 第三阶段',fixed:'同笔重画 · 第四阶段',hd:'高清照片 · 第四阶段',photo:'照片精绘 · 第三阶段'};
 $('modelName').textContent=source?(models[doc.engine]||(doc.format==='draw-jepa/2'?'彩色重画 · 第二阶段':'线稿重画 · 第一阶段')):'';
 for(const [id,mode] of [['stage3','adapted'],['stage4','fixed'],['stage5','plan'],['stage6','world'],['stage7','joint'],['stage8','split']]){
   $(id).disabled=!source;
   $(id).classList.toggle('active',doc.engine===mode&&doc.strokes.length===Number($('budget').value));
 }
 $('resolution').textContent=doc.size+' × '+doc.size;
 $('upgrade').hidden=!source||doc.engine==='hd';
 $('rerun').hidden=!source;
 $('rerun').textContent=doc.engine==='photo'?'用第二阶段重画':'用第三阶段重画';
 $('hint').textContent=filled(brush)&&tool==='pen'?'沿轮廓拖动，松开后闭合填色。':'选择一笔可移动、调色或更换笔刷。';
}
function newStroke(p){
 const s={tool:brush,color,width,points:[p]};
 if(brush==='air'){s.core=.12;s.points.push(p)}
 if(graded(brush)){s.color2=second;s.angle=angle}
 if(opacity!==1)s.opacity=opacity;
 if(brush!=='pen'||opacity!==1)doc.format=doc.size===1024?'draw-jepa/3':'draw-jepa/2';
 return s;
}
