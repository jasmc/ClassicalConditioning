const fs = require("node:fs");
const path = require("node:path");
const sharp = require("sharp");
const name="figure-02-full-reinforcement-20261228-v01",folder=path.join(process.cwd(),"../Paper Figures/Workspace/Figures/figure-02/assembly/studies",name);
(async()=>{
for(const [suffix,width] of [["",1308],["-alternative",1542],["-contrasts",1230]]){
 const stem=path.join(folder,name+suffix);
 if (fs.lstatSync(folder).isSymbolicLink() || fs.lstatSync(stem+".svg").isSymbolicLink()) throw Error(stem);
 const source = fs.readFileSync(stem+".svg");
 if (/href=["'](?:file|http|https):/i.test(source.toString())) throw Error("nonlocal SVG");
 await sharp(source,{density:300}).flatten({background:"white"}).resize(width).png().toFile(stem+".png");
 console.log(await sharp(stem+".png").metadata().then(m=>[m.width,m.height]))
}
})().catch(err=>{console.error(err);process.exitCode=1})
