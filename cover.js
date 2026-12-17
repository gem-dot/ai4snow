// Regenerate the README artwork: node cover.js
const fs=require('node:fs'), scenes=require('./dist/visual.js'),lab=require('./dist/analysis.js');
const frame=lab.fixture()[1][58];
const poster='<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="600" viewBox="0 0 1440 600">'+
  '<title>AI4Snow · Turn Lab</title>'+scenes.backdrop()+scenes.draw(frame,true)+
  '<g fill="#102942" font-family="Arial, Helvetica, sans-serif">'+
  '<text x="90" y="156" font-size="25" letter-spacing="4" font-weight="600">SNOWBOARD   /   TURN LAB</text>'+
  '<text x="80" y="284" font-size="118" font-weight="800" letter-spacing="-6">AI4Snow</text>'+
  '<text x="90" y="341" font-size="32" font-weight="600">A frame-by-frame timing study.</text>'+
  '<text x="90" y="480" font-size="24" font-weight="500">4 synthetic turns   ·   25 FPS   ·   Runs offline</text></g></svg>';
fs.writeFileSync(__dirname+'/cover.svg',poster+'\n');

