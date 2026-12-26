'use strict';
function validate(data){
 if(!['draw-jepa/1','draw-jepa/2','draw-jepa/3'].includes(data?.format)||![256,1024].includes(data.size)||!Array.isArray(data.strokes)||data.strokes.length>80000)throw Error('不支持的画板格式');
 for(const s of data.strokes){
   const validColor=c=>typeof c==='string'&&/^#[0-9a-f]{6}$/i.test(c);
   if(typeof s.tool!=='string'||!Object.hasOwn(brushes,s.tool)||
      (s.tool==='air'&&(!Number.isFinite(s.core)||s.core<0||s.core>=1||s.points?.length!==2))||
      (graded(s.tool)&&!validColor(s.color2))||
      (s.axis!==undefined&&(!Array.isArray(s.axis)||s.axis.length!==4||!s.axis.every(v=>Number.isFinite(v)&&Math.abs(v)<10000)))||
      (s.opacity!==undefined&&(!Number.isFinite(s.opacity)||s.opacity<0||s.opacity>1))||
      (s.angle!==undefined&&!Number.isFinite(s.angle))||!validColor(s.color)||!Number.isFinite(s.width)||s.width<=0||s.width>256||
      !Array.isArray(s.points)||!s.points.length||!s.points.every(p=>Array.isArray(p)&&p.length===2&&p.every(x=>Number.isFinite(x)&&Math.abs(x)<=4096)))
      throw Error('笔画数据不完整');
 }
 return data;
}
const busy=()=>document.body.classList.contains('busy');
async function loadImage(file,name,key='',first=false,override=''){
 if(busy())return;
 pause();document.body.classList.add('busy');notice('正在识别笔画…',true);
 const controller=new AbortController(),started=performance.now();
 let interval;
 try{
   if(file.size>12*1024*1024)throw Error('文件不能超过 12 MB');
   const mode=override||(key?(key.startsWith('h')?'hd':key.startsWith('p')?'photo':key.startsWith('c')?'color':'line'):$('mode').value);
   if(mode==='hd')notice('正在生成 1024 × 1024 高清笔触…',true);
   const budget=$('budget').value;
   if(['plan','fixed','adapted'].includes(mode))notice('正在按 '+Number(budget).toLocaleString()+' 笔重画…',true);
   if(mode==='world')notice('正在推演多笔方案 · '+Number(budget).toLocaleString()+' 笔',true);
   if(mode==='joint')notice('正在联合编码和推演 · '+Number(budget).toLocaleString()+' 笔',true);
   if(mode==='split')notice('正在分支编码和推演 · '+Number(budget).toLocaleString()+' 笔',true);
   const label=$('notice').textContent;
   const elapsed=document.createElement('span'),stop=document.createElement('button');
   stop.textContent='停止等待';stop.onclick=()=>controller.abort();
   stop.title='保留当前画布，本次计算可能仍会在本机完成';
   const tick=()=>{
     const seconds=Math.floor((performance.now()-started)/1000);
     elapsed.textContent=label+' '+seconds+' 秒';
   };
   tick();$('notice').replaceChildren(elapsed,stop);
   interval=setInterval(tick,1000);
   const response=await fetch('/predict?mode='+mode+'&budget='+budget,{method:'POST',body:file,signal:controller.signal});
   if(!response.headers.get('content-type')?.includes('application/json'))throw Error('本机服务返回错误，请检查画板服务。');
   const result=await response.json();
   if(!response.ok)throw Error(result.error);
   validate(result);
   if(!first)checkpoint();
   doc=result;title=name;source=key?'/samples/'+key+'.png':URL.createObjectURL(file);example=key;
   reset();$('notice').hidden=true;
   if(!doc.strokes.length)notice('未识别到笔画，请尝试白底深色线稿');
 }catch(err){
   notice(err.name==='AbortError'?'已停止等待，保留原画布。本机计算可能仍在继续。':
          err instanceof TypeError?'无法连接画板服务，请双击「启动画板.cmd」。':err.message);
 }
 finally{clearInterval(interval);document.body.classList.remove('busy')}
}
async function sample(item,first=false){
 try{
   const res=await fetch('/samples/'+item.id+'.png');
   await loadImage(await res.blob(),item.name,item.id,first);
 }catch{notice('无法加载样例')}
}
async function openFile(file){
 if(!file||busy())return;
 const name=file.name.replace(/\.[^.]+$/,'');
 if(!/\.json$/i.test(file.name))return loadImage(file,name);
 try{
   if(file.size>32000000)throw Error('文件过大');
   const data=validate(JSON.parse(await file.text()));
   checkpoint();doc=data;source=example='';title=name;reset()
 }catch{notice('无法读取，请选择笔序导出的 JSON 文件')}
}
for(let [id,input] of [['upload','imageFile'],['open','jsonFile']]){
 $(id).onclick=()=>$(input).click();
 $(input).onchange=e=>{openFile(e.target.files[0]);e.target.value=''};
}
window.ondragover=e=>e.preventDefault();
window.ondrop=e=>{e.preventDefault();openFile(e.dataTransfer.files[0])};
function save(blob,ext){
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=title+'.'+ext;
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000);
}
$('export').onclick=()=>$('menu').hidden=!$('menu').hidden;
document.addEventListener('click',e=>{if(!e.target.closest('#export'))$('menu').hidden=true});
for(let b of $('menu').children)b.onclick=()=>{
 const type=b.dataset.save;
 if(type==='png'){
   const c=document.createElement('canvas');c.width=c.height=1024;
   paint(c.getContext('2d'),doc.strokes.length,false);c.toBlob(blob=>save(blob,type));return;
 }
 if(type==='json')return save(new Blob([JSON.stringify(doc)],{type:'application/json'}),type);
 save(new Blob([svgDocument(doc)],{type:'image/svg+xml'}),type)
};
window.onkeydown=e=>{
 if(busy()||drag||e.target.matches('input,select'))return;
 let key=e.key.toLowerCase();
 let id=(e.ctrlKey||e.metaKey)?({z:e.shiftKey?'redo':'undo',y:'redo'})[key]:({v:'select',b:'pen',e:'erase',delete:'remove',' ':'play'})[key];
 if(id){e.preventDefault();$(id).click()}
};
configureBrush();
reset();
async function redraw(mode){
 const prev=source,name=title,key=example;
 try{
   const blob=await (await fetch(prev)).blob();
   if(prev===source)await loadImage(blob,name,key,false,mode);
 }catch{notice('原始图片不可用，请重新导入')}
};
$('rerun').onclick=()=>redraw(doc.engine==='photo'?'color':'photo');
$('upgrade').onclick=()=>redraw('hd');
function catalog(mode,first=false){
 $('hd').classList.toggle('active',mode==='hd');
 $('photos').classList.toggle('active',mode==='photo');
 $('colors').classList.toggle('active',mode==='color');
 $('lines').classList.toggle('active',mode==='line');
 return fetch('/samples?mode='+mode).then(r=>r.json()).then(items=>{
   $('examples').replaceChildren();
   for(let item of items){
     let b=document.createElement('button');b.title=item.name;b.dataset.key=item.id;
     let img=new Image();img.src='/samples/'+item.id+'.png';img.alt=item.name;
     b.append(img);b.onclick=()=>sample(item);$('examples').append(b);
     b.classList.toggle('active',item.id===example);
   }
   if(first&&!stack.length&&!doc.strokes.length)sample(items[0],true);
 }).catch(()=>notice('请检查本机服务'));
}
$('lines').onclick=()=>catalog('line');
$('photos').onclick=()=>catalog('photo');
$('hd').onclick=()=>catalog('hd');
$('colors').onclick=()=>catalog('color');
catalog('color',true);
$('stage3').onclick=()=>redraw('adapted');
$('stage4').onclick=()=>redraw('fixed');
$('stage5').onclick=()=>redraw('plan');
$('stage6').onclick=()=>redraw('world');
$('stage7').onclick=()=>redraw('joint');
$('stage8').onclick=()=>redraw('split');
$('budget').onchange=brushPanel;
