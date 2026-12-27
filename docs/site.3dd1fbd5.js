(function(){
"use strict";
var eye=document.getElementById("eye");if(!eye||!eye.getContext)return;
var reduce=window.matchMedia&&matchMedia("(prefers-reduced-motion: reduce)").matches;
var S=900,V=230,N=28;
// seeded random
var seed=7;function rnd(){seed=(seed*16807)%2147483647;return(seed-1)/2147483646}
function R(a,b){return a+rnd()*(b-a)}
// ---------- draw an invented tissue slide ----------
var field=document.createElement("canvas");field.width=field.height=S;
var f=field.getContext("2d");
f.fillStyle="#f1c9da";f.fillRect(0,0,S,S);
// stroma fibres
for(var i=0;i<520;i++){var x=R(0,S),y=R(0,S),a=R(-.5,.5)+Math.sin(y/90),l=R(20,70);
 f.strokeStyle="rgba("+(220+R(-15,15)|0)+","+(130+R(-25,20)|0)+","+(165+R(-20,20)|0)+","+R(.25,.6)+")";
 f.lineWidth=R(1,3);f.beginPath();f.moveTo(x,y);f.quadraticCurveTo(x+Math.cos(a)*l/2,y+Math.sin(a)*l/2+R(-8,8),x+Math.cos(a)*l,y+Math.sin(a)*l);f.stroke()}
function nuc(x,y,r,c){f.fillStyle=c;f.beginPath();f.ellipse(x,y,r*R(.8,1.2),r*R(.6,1),R(0,3.14),0,6.29);f.fill()}
// fat: big pale cells
for(i=0;i<5;i++){var cx=R(80,S-80),cy=R(80,S-80);
 for(var k=0;k<26;k++){var px=cx+R(-110,110),py=cy+R(-110,110),pr=R(16,34);
  f.fillStyle="#fbf3f6";f.strokeStyle="#d98fb0";f.lineWidth=1.5;f.beginPath();f.ellipse(px,py,pr,pr*R(.75,1),R(0,3),0,6.29);f.fill();f.stroke()}}
// glands: rings of nuclei round a pale lumen
for(i=0;i<9;i++){var gx=R(60,S-60),gy=R(60,S-60),gr=R(26,52);
 f.fillStyle="#fde9f0";f.beginPath();f.ellipse(gx,gy,gr,gr*.8,R(0,3),0,6.29);f.fill();
 f.fillStyle="rgba(190,120,190,.55)";f.beginPath();f.ellipse(gx,gy,gr+12,(gr+12)*.8,0,0,6.29);f.ellipse(gx,gy,gr,gr*.8,0,0,6.29,true);f.fill("evenodd");
 var n=Math.round(gr*.9);for(k=0;k<n;k++){var t=k/n*6.283;nuc(gx+Math.cos(t)*(gr+6),gy+Math.sin(t)*(gr+6)*.8,R(3.2,4.6),"rgba(70,40,130,.85)")}}
// dense lymphocyte patches
for(i=0;i<6;i++){var lx=R(60,S-60),ly=R(60,S-60),lr=R(50,95);
 for(k=0;k<380;k++){var a2=R(0,6.283),d=Math.sqrt(rnd())*lr;nuc(lx+Math.cos(a2)*d,ly+Math.sin(a2)*d,R(2.4,3.6),"rgba(55,30,115,"+R(.6,.95)+")")}}
// scattered nuclei everywhere
for(i=0;i<900;i++)nuc(R(0,S),R(0,S),R(1.8,3.4),"rgba(90,55,150,"+R(.35,.8)+")");
// debris / mucus tint
for(i=0;i<5;i++){var mx=R(0,S),my=R(0,S),g=f.createRadialGradient(mx,my,0,mx,my,R(70,140));g.addColorStop(0,"rgba(170,150,210,.35)");g.addColorStop(1,"rgba(170,150,210,0)");f.fillStyle=g;f.fillRect(0,0,S,S)}

// ---------- features, as in src/features.py ----------
var small=document.createElement("canvas");small.width=small.height=N;
var sc=small.getContext("2d",{willReadFrequently:true});sc.imageSmoothingEnabled=true;sc.imageSmoothingQuality="high";
function grab(x,y){sc.clearRect(0,0,N,N);sc.drawImage(field,x,y,V,V,0,0,N,N);return sc.getImageData(0,0,N,N).data}
function gray(px){var g=new Float32Array(N*N);for(var i=0;i<N*N;i++)g[i]=.299*px[i*4]+.587*px[i*4+1]+.114*px[i*4+2];return g}
var COS=[],SIN=[];for(var p=0;p<8;p++){COS.push(Math.cos(2*Math.PI*p/8));SIN.push(Math.sin(2*Math.PI*p/8))}
function bits(g,r,c){var out=[],ctr=g[r*N+c];
 for(var p=0;p<8;p++){var sx=c+COS[p],sy=r-SIN[p],x0=Math.floor(sx),y0=Math.floor(sy),x1=Math.min(x0+1,N-1),y1=Math.min(y0+1,N-1),dx=sx-x0,dy=sy-y0;
  var top=g[y0*N+x0]*(1-dx)+g[y0*N+x1]*dx,bot=g[y1*N+x0]*(1-dx)+g[y1*N+x1]*dx,nb=top*(1-dy)+bot*dy;out.push(nb>=ctr-1e-5?1:0)}
 return out}
function code(b){var t=0,o=0;for(var p=0;p<8;p++){o+=b[p];if(b[p]!==b[(p+7)%8])t++}return t<=2?o:9}
function desc(px){var g=gray(px),h=new Float32Array(58),cnt=0;
 for(var r=1;r<N-1;r++)for(var c=1;c<N-1;c++){h[code(bits(g,r,c))]++;cnt++}
 for(var i=0;i<10;i++)h[i]/=cnt;
 for(i=0;i<N*N;i++){h[10+(px[i*4]>>4)]+=1/(N*N);h[26+(px[i*4+1]>>4)]+=1/(N*N);h[42+(px[i*4+2]>>4)]+=1/(N*N)}
 return{h:h,g:g}}
function chi(a,b){var s=0;for(var i=0;i<58;i++){var d=a[i]+b[i];if(d>0)s+=(a[i]-b[i])*(a[i]-b[i])/d}return s}

// ---------- gallery of patches from the same slide ----------
var gal=[];seed=99;
for(i=0;i<72;i++){var gx2=R(0,S-V)|0,gy2=R(0,S-V)|0,px2=grab(gx2,gy2);
 var img=new ImageData(new Uint8ClampedArray(px2),N,N);gal.push({x:gx2,y:gy2,h:desc(px2).h,img:img})}

// ---------- UI ----------
var ctx=eye.getContext("2d"),thumb=document.getElementById("thumb"),tctx=thumb.getContext("2d");
var lbpEl=document.getElementById("lbp"),rgbEl=document.getElementById("rgb"),rankEl=document.getElementById("rank"),nbEl=document.getElementById("nb"),codeEl=document.getElementById("code");
function mk(el,n){var a=[];for(var i=0;i<n;i++){var b=document.createElement("i");el.appendChild(b);a.push(b)}return a}
var lb=mk(lbpEl,10),rb=mk(rgbEl,48);
var cells=[];for(i=0;i<9;i++){var s=document.createElement("span");if(i===4)s.className="c";nbEl.appendChild(s);cells.push(s)}
var slots=[];for(i=0;i<5;i++){var li=document.createElement("li"),cv=document.createElement("canvas");cv.width=cv.height=N;var lab=document.createElement("span");li.appendChild(cv);li.appendChild(lab);rankEl.appendChild(li);slots.push({c:cv.getContext("2d"),l:lab})}
var ox=(S-V)/2,oy=(S-V)/2,dpr=Math.min(window.devicePixelRatio||1,2),size=0;
function fit(){var w=eye.clientWidth;if(!w)return;size=Math.round(w*dpr);eye.width=eye.height=size;draw()}
function draw(){if(!size)return;ctx.imageSmoothingEnabled=true;ctx.drawImage(field,ox,oy,V,V,0,0,size,size);
 var g=ctx.createRadialGradient(size/2,size/2,size*.3,size/2,size/2,size*.52);g.addColorStop(0,"rgba(18,15,23,0)");g.addColorStop(1,"rgba(18,15,23,.55)");ctx.fillStyle=g;ctx.fillRect(0,0,size,size);
 ctx.strokeStyle="rgba(18,15,23,.35)";ctx.lineWidth=Math.max(1,dpr);ctx.beginPath();ctx.moveTo(size/2-12*dpr,size/2);ctx.lineTo(size/2+12*dpr,size/2);ctx.moveTo(size/2,size/2-12*dpr);ctx.lineTo(size/2,size/2+12*dpr);ctx.stroke()}
var pending=false;
function analyse(){pending=false;var px=grab(Math.round(ox),Math.round(oy));tctx.putImageData(new ImageData(new Uint8ClampedArray(px),N,N),0,0);
 var d=desc(px),h=d.h,i,m=0;
 for(i=0;i<10;i++)m=Math.max(m,h[i]);for(i=0;i<10;i++)lb[i].style.height=(4+96*h[i]/(m||1))+"%";
 m=0;for(i=10;i<58;i++)m=Math.max(m,h[i]);for(i=0;i<48;i++)rb[i].style.height=(2+98*h[10+i]/(m||1))+"%";
 var r=14,c=14,b=bits(d.g,r,c),order=[3,2,1,4,-1,0,5,6,7];
 for(i=0;i<9;i++){var v,cell=cells[i];if(order[i]<0){v=d.g[r*N+c];cell.textContent="c"}else{var p=order[i];v=d.g[(r-Math.round(SIN[p]))*N+(c+Math.round(COS[p]))];cell.textContent=b[p]}
  v=Math.round(v);cell.style.background="rgb("+v+","+v+","+v+")";cell.style.color=v>130?"#120f17":"#f3ece2"}
 var k=code(b);codeEl.textContent="riu2 label: "+k+(k===9?" (not uniform)":" ("+k+" ones)");
 var ranked=gal.map(function(e){return{e:e,d:chi(h,e.h)}}).sort(function(a,b){return a.d-b.d}).slice(0,5);
 for(i=0;i<5;i++){slots[i].c.putImageData(ranked[i].e.img,0,0);slots[i].l.textContent="χ² "+ranked[i].d.toFixed(3)}}
function update(){draw();if(!pending){pending=true;requestAnimationFrame(analyse)}}
function clamp(){ox=Math.max(0,Math.min(S-V,ox));oy=Math.max(0,Math.min(S-V,oy))}
var drag=null,idle=0;
eye.addEventListener("pointerdown",function(e){drag={x:e.clientX,y:e.clientY};idle=0;try{eye.setPointerCapture(e.pointerId)}catch(_){}});
eye.addEventListener("pointermove",function(e){if(!drag)return;var k=V/eye.clientWidth;ox-=(e.clientX-drag.x)*k;oy-=(e.clientY-drag.y)*k;drag={x:e.clientX,y:e.clientY};clamp();update()});
function up(){drag=null;idle=performance.now()}
eye.addEventListener("pointerup",up);eye.addEventListener("pointercancel",up);
eye.tabIndex=0;
eye.addEventListener("keydown",function(e){var s=12,m={ArrowLeft:[-s,0],ArrowRight:[s,0],ArrowUp:[0,-s],ArrowDown:[0,s]}[e.key];if(!m)return;e.preventDefault();ox+=m[0];oy+=m[1];clamp();idle=performance.now();update()});
var lastT=0;
function drift(t){if(!drag&&t-idle>3500&&visible){var dt=Math.min(50,t-lastT)/1000;ox+=Math.cos(t/9000)*9*dt;oy+=Math.sin(t/7000)*7*dt;if(ox<=0||ox>=S-V||oy<=0||oy>=S-V){clamp()}draw();if(t-lastA>260){lastA=t;analyse()}}lastT=t;requestAnimationFrame(drift)}
var lastA=0,visible=true;
if("IntersectionObserver" in window)new IntersectionObserver(function(es){visible=es[0].isIntersecting}).observe(eye);
window.addEventListener("resize",function(){var w=Math.round(eye.clientWidth*dpr);if(w!==size)fit()});
fit();analyse();
if(!reduce)requestAnimationFrame(function(t){lastT=t;idle=t;requestAnimationFrame(drift)});
})();
