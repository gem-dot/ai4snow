import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
process.chdir(path.dirname(fileURLToPath(import.meta.url)));
const work=process.env.A4WORK||'/tmp/ai4snow-1788/master', out=path.resolve('..');
const preview=process.argv.length>2,long=process.env.CUT==='review';
const chrome=process.env.CHROME||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const profile=fs.mkdtempSync(path.join(os.tmpdir(),'snow-film-'));
const browser=spawn(chrome,['--headless=new','--remote-debugging-pipe','--user-data-dir='+profile,'--no-first-run','--disable-background-networking','--disable-gpu','--no-default-browser-check','--disable-dev-shm-usage','--allow-file-access-from-files','about:blank'],{stdio:['ignore','ignore','ignore','pipe','pipe']});
let msg='',seq=0,sessionId,req=new Map();
browser.stdio[4].setEncoding('utf8').on('data',d=>{
 let a=(msg+d).split('\0');msg=a.pop();
 for(let s of a){const {id,result,error}=JSON.parse(s);if(req.has(id)){let [res,rej]=req.get(id);req.delete(id);if(error)rej(Error(error.message));else res(result)}}
});
function cdp(method,params={}){return new Promise((r,j)=>{let id=++seq;req.set(id,[r,j]);browser.stdio[3].write(JSON.stringify({method,params,id,sessionId})+'\0')})}
async function js(expression){let r=await cdp('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);return r.result.value}
let ff;
try{
 fs.writeFileSync(work+'/stage.html','<!doctype html><meta charset="utf-8"><canvas width="1080" height="1920"></canvas>');
 const {targetId}=await cdp('Target.createTarget',{url:'about:blank'});
 ({sessionId}=await cdp('Target.attachToTarget',{targetId,flatten:true}));
 await cdp('Page.enable');await cdp('Page.navigate',{url:pathToFileURL(work+'/stage.html').href});
 while(!await js("!!document.querySelector('canvas')"))await new Promise(r=>setTimeout(r,50));
 const code='const review='+long+';\n'+['style','app','rider'].map(f=>fs.readFileSync(f+'.js','utf8')).join('\n');
 await js('const poses='+fs.readFileSync('pose.json','utf8')+';\n'+code);
 if(!preview)ff=spawn(process.env.FF||'ffmpeg',['-v','warning','-hide_banner','-y','-f','image2pipe','-framerate','50','-vcodec','mjpeg','-i','pipe:0','-an','-vf','scale=in_range=full:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p','-threads','5','-c:v','libx264','-preset','fast','-crf','15','-profile:v','high','-level','4.2','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-movflags','+faststart',out+(long?'/IMG_1788_Coach.mp4':'/AI4Snow_1788.mp4')],{stdio:['pipe','ignore','inherit']});
 const frames=preview?process.argv.slice(2).map(Number):Array.from({length:long?700:575},(_,i)=>i);
 for(let i of frames){
  let buf=Buffer.from(await js('paint('+i+')'),'base64');
  if(preview)fs.writeFileSync(work+'/p'+i+'.jpg',buf);
  else{if(!ff.stdin.write(buf))await once(ff.stdin,'drain');if(!(i%50))console.log(i,Date.now())}
 }
 if(ff){ff.stdin.end();let [status]=await once(ff,'exit');if(status)throw Error('encode '+status)}
}finally{browser.kill();ff?.stdin.end();await once(browser,'exit');fs.rmSync(profile,{recursive:true,force:true,maxRetries:3})}
