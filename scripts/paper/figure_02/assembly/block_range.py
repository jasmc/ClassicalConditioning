"""Rescale the authenticated December block plots only. Run from Analysis with -I -S -B."""
from pathlib import Path
import sys,stat,json,hashlib,os
root=Path.cwd()
assert root==Path("F:/Analysis + Paper/Analysis")
home=root.parent
def local(p):
    assert home in p.parents and '..' not in p.parts and ':' not in str(p)[2:],p
    for x in [*reversed(p.parents),p]:
        if x==home.parent:continue
        try: a=x.lstat()
        except FileNotFoundError:break
        assert not a.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT,x
    return p
sys.path[:0]=[str(local(root)),str(local(root/'.venv/Lib/site-packages'))]
from scripts.paper.figure_02 import population as pop
import numpy as np
import re
from datetime import datetime, timezone
def sha(p):return hashlib.sha256(local(p).read_bytes()).hexdigest()
def read(p):return json.loads(local(p).read_bytes())
base=local(home/'Paper Figures/Workspace')
s=local(base/'Shared Studies/cross-figure-reviews')
v=local(s/'delay-trace-20261227-v12')
a=local(pop.ART)
from xml.etree import ElementTree as ET
def frozen():
    stamps={}
    for q in (1,2):
        state=read(root/f'docs/paper/figures/figure-0{q}/current-state.json')['frozen_display']
        for k in ('working_svg','legend','freeze_manifest'):
            z=state[k]
            loc=Path(z['path'])
            p=local(base/f'Figures/figure-0{q}/frozen'/loc.parent.name/loc.name)
            assert sha(p)==z['sha256'],p
            stamps[str(p)]=z['sha256']
    return stamps

OUT=local(s/'delay-trace-20261229-v13')
svg='{http://www.w3.org/2000/svg}'
ET.register_namespace('',svg[1:-1])
ET.register_namespace('xlink','http://www.w3.org/1999/xlink')
num=r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?'
def points(p):
    return np.array([float(i) for i in re.findall(num,p.get('d'))]).reshape(-1,2)
def line(p,ys):
    xy=points(p)
    cmds=re.findall('[ML]',p.get('d'))
    assert len(cmds)==len(xy)==len(ys)
    p.set('d',' '.join(f'{c} {x:.8f} {y:.8f}' for c,(x,_),y in zip(cmds,xy,ys,strict=True)))
    near(points(p)[:,1],ys)
def near(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=0.00001)
def el(g,key):
    n=g.find(".//*[@id='"+key+"']")
    assert n is not None,key
    return n
def ticks(g):
    pairs={'−0.40':'−0.30','−0.20':'−0.15','0.20':'0.15','0.40':'0.30'}
    found=[]
    for t in g.findall('.//{*}text'):
        if t.text in pairs:
            found.append(t.text)
            t.text=pairs[t.text]
    assert sorted(found)==sorted(pairs)
    for p in g:
        if '-ytick-' in p.get('id',''):
            p.set('id',p.get('id').replace('0.4','0.3').replace('0.2','0.15'))
    g.set('data-y-min','-0.30')
    g.set('data-y-max','0.30')
def edge_marks(g,mid,height,cols,small):
    # Recount each phase independently, including both tails. Untouched plot coordinates
    # outside the main frame still draw through its original SVG clip path.
    for n in list(g):
        if n.get('id','').startswith('block-outside-') or (n.tag==svg+'path' and 'h-5.4Z' in n.get('d','')):
            g.remove(n)
        elif (n.text or '').strip().isdecimal() or (n.get('id','').startswith('text_') and n[0].text.isdecimal()):
            g.remove(n)
    report=[]
    for x,color,arm,phase,vals in cols:
        for side in [1,-1]:
            count=int((vals*side>.30).sum())
            if not count:continue
            name='high' if side>0 else 'low'
            e=ET.SubElement(g,svg+'g',{'id':f"edge-{g.get('id')}-{arm}-{phase}-{name}",'data-count':str(count)})
            w,h,dx,fs=(1.61,2.95,3.0,6) if small else (2.7,4.4,4.3,8)
            y=mid-side*(height/2-.15)
            ET.SubElement(e,svg+'path',d=f'M{x} {y}l{w} {side*h}h{-2*w}Z',fill=color)
            if count>1:
                # On the far right put the label inside the frame.
                left=arm!='control' and phase=='LT'
                t=ET.SubElement(e,svg+'text',{'x':str(x-dx if left else x+dx),'y':str(y+side*h/2+fs*.35-(fs*.35 if side<0 else 0)),
                        'text-anchor':'end' if left else 'start','style':f'font-family:Arial;font-size:{fs}px;fill:#000000'})
                t.text=str(count)
            report.append([arm,phase,name,count])
    return report

def main_block(doc,k,folder):
    g=el(doc,'block-plot-'+k)
    ticks(g)
    bottom,top=points(g[0][0])[[0,2],1]
    mid,height=(bottom+top)/2,bottom-top
    xs=np.array([float(n.get('x')) for n in g.findall('.//{*}text') if n.text in ('PT','ET','LT')])
    df=pop.table(folder+'/fish-blocks.csv')
    df=df[df.Eligible]
    groups={p.get('data-acquisition'):p for p in g if p.get('data-acquisition')}
    assert set(groups)==set(df.fish_id)
    summaries=[p for p in g if p.get('id','').startswith(('line2d_','LineCollection_'))][-8:]
    cols=[]
    def update(n,x,vals):
        old=mid-height*vals/.8
        new=mid-height*vals/.6
        markers=n.findall('.//{*}use')
        near([float(m.get('x')) for m in markers],x)
        near([float(m.get('y')) for m in markers],old)
        for marker,val in zip(markers,new,strict=True):marker.set('y',f'{val:.8f}')
        path=n.find('{*}path')
        if path is not None:
            near(points(path),np.c_[x,old])
            line(path,new)
    for j,arm in enumerate(['control','delay' if k=='d' else 'trace']):
        matrix=df[df.condition_id==arm].pivot(index='fish_id',columns='Selected block order',values=df.columns[2])
        x=xs[j*3:j*3+3]
        for fish,row in matrix.iterrows():
            mask=row.notna().values
            update(groups[fish],x[mask],row.values[mask])
        lo,med,hi=np.nanpercentile(matrix,[25,50,75],axis=0)
        for i,bar in enumerate(summaries[3*j]):
            values=np.array([lo[i],hi[i]])
            near(points(bar)[:,1],mid-height*values/.8)
            line(bar,mid-height*values/.6)
        for idx,vals in [(3*j+1,lo),(3*j+2,hi),(6+j,med)]:update(summaries[idx],x,vals)
        color='#00aeef' if not j else {'d':'#ec008c','e':'#f15a29','f':'#913619'}[k]
        for i,phase in enumerate(['PT','ET','LT']):cols.append((x[i],color,arm,phase,matrix[i].dropna()))
    return edge_marks(g,mid,height,cols,True)

def companion_block(doc,k,fish,summary):
    g=el(doc,'block-'+k)
    ticks(g)
    mid,height=float(g.get('data-y0')),float(g.get('data-height'))
    def y(value,limit):
        return mid-height*max(-limit,min(value,limit))/(2*limit)
    rows=fish[fish.Eligible & fish.scope.eq(k)]
    groups={p.get('id')[7:]:p for p in g if p.get('id','').startswith('fish-'+k+'-')}
    assert set(groups)==set(rows.fish_id)
    cols=[]
    positions={}
    for arm in ['control','delay' if k=='H' else 'trace']:
        prev=None
        for phase in ('PT','ET','LT'):
            cell=el(g,f'ci-{k}-{arm}-{phase}')
            x=float(cell[3].get('cx'))
            positions[arm,phase]=x
            values=rows.loc[rows.condition_id.eq(arm)&rows.phase.eq(phase),'estimate']
            item,=summary[summary.scope.eq(k)&summary.arm.eq(arm)&summary.phase.eq(phase)].itertuples()
            assert int(cell.get('data-n'))==item.n==len(values)
            near(values.median(),item.median)
            near(float(cell[3].get('cy')),y(item.median,.4))
            cell[3].set('cy',str(y(item.median,.3)))
            for bar,pair in zip(list(cell)[:3],[(item.low,item.high),(item.low,item.low),(item.high,item.high)],strict=True):
                assert max(map(abs,pair))<.30
                near(points(bar)[:,1],[y(n,.4) for n in pair])
                line(bar,[y(n,.3) for n in pair])
            if prev is not None:
                connector=g[list(g).index(cell)-1]
                near(points(connector)[:,1],[y(prev,.4),y(item.median,.4)])
                line(connector,[y(prev,.3),y(item.median,.3)])
            prev=item.median
            marker=groups[rows.fish_id.loc[values.index[0]]].find('{*}circle')
            cols.append((x,marker.get('fill'),arm,phase,values))
    for ident,subset in rows.groupby('fish_id'):
        n=groups[ident]
        xy={}
        for pt,row in zip(n.findall('{*}circle'),subset.sort_values('order').itertuples(),strict=True):
            x=float(pt.get('cx'))
            near(x,positions[row.condition_id,row.phase])
            near(float(pt.get('cy')),y(row.estimate,.4))
            xy[round(x,4)]=row.estimate
            pt.set('cy',str(y(row.estimate,.3)))
        for path in n.findall('{*}path'):
            vals=[xy[round(x,4)] for x in points(path)[:,0]]
            near(points(path)[:,1],[y(n,.4) for n in vals])
            line(path,[y(n,.3) for n in vals])
    return edge_marks(g,mid,height,cols,False)

# The drawing template stays pinned after installation of the revised default artwork.
source_art = getattr(pop, '_source_artwork', pop.artwork)

def legend(layout):
    text=source_art(layout,'legend.md').decode().replace('\r','')
    text=text.replace('±0.40','±0.30').replace('28 December 2026','29 December 2026')
    text=text.replace('../../../../../../../','../../../../../').replace('../supplements/','../../../Figures/figure-02/assembly/studies/supplements/')
    text=text.replace(pop.VERSION+'-alternative','Figure-2-alternative').replace(pop.VERSION+'-legend','Figure-2-legend')
    return text.replace('./'+pop.VERSION+'-contrasts.svg','../../../Figures/figure-02/assembly/studies/'+pop.VERSION+'/'+pop.VERSION+'-contrasts.svg')

def png(data,width):
    import subprocess
    # Sharp receives only the checked standalone SVG via stdin.
    for n in ET.fromstring(data).iter():
        for k,ref in n.attrib.items():
            if k.endswith('href'):assert ref.startswith(('#','data:')),ref[:55]
    runtime=Path(os.environ['USERPROFILE'])/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node'
    assert runtime.drive.upper()=='C:'
    js="""const fs=require('node:fs'),sharp=require(process.argv[1]);
    if (sharp.versions.sharp!=='0.35.5') throw Error('Check renderer version');
    sharp(fs.readFileSync(0),{density:300}).flatten({background:'white'}).resize(Number(process.argv[2]))
    .png().toBuffer().then(async b=>{
        if(Number(process.argv[2])===1962){
            // Preserve the approved browser rendering of all non-H panels, including embedded fonts.
            const area={left:48,top:1962,width:652,height:312};
            const block=await sharp(b).extract(area).png().toBuffer();
            b=await sharp(process.argv[3]).composite([{input:block,left:area.left,top:area.top}]).png().toBuffer();
        }
        process.stdout.write(b);
    }).catch(e=>{console.error(e);process.exitCode=1;});"""
    return subprocess.run([runtime/'bin/node.exe','-e',js,runtime/'node_modules/sharp',str(width),local(v/'Figure-1.png')],
            input=data,stdout=subprocess.PIPE,check=True,cwd=root).stdout

def build():
    if not __debug__: raise RuntimeError("Run with validation enabled")
    styles=frozen()
    pop.inputs()
    fish,tests=pop.alternative()
    summary=pop.table('alternative/summary.csv')
    sources=read(a/'manifest.json')
    assert sha(a/'manifest.json')==pop.ART_SHA
    assert sha(v/'manifest.json')==sources['inputs'][str(v/'manifest.json')]
    for name in ['Figure-1.svg','Figure-1.png','legend.md']:
        assert sha(v/name)==read(v/'manifest.json')['files'][name]
    files={}
    for layout,name in [('main','Figure-2'),('alternative','Figure-2-alternative')]:
        data=pop.artwork(layout)
        pop.require_artwork(data,layout)
        files[name]=source_art(layout)
    files['Figure-1']=(v/'Figure-1.svg').read_bytes()
    docs={k:ET.fromstring(b) for k,b in files.items()}
    changes={}
    for k,folder in zip('def',['delay','trace3','trace10']):
        changes['main-'+k]=main_block(docs['Figure-2'],k,folder)
    for k,ref in zip('HDE','def'):
        doc=docs['Figure-1' if k=='H' else 'Figure-2-alternative']
        marks=companion_block(doc,k,fish,summary)
        assert marks==changes['main-'+ref]
        changes['alternative-'+k]=marks
    payload={}
    for name,width in [('Figure-1',1962),('Figure-2',1308),('Figure-2-alternative',1542)]:
        doc=docs[name]
        svg_data=ET.tostring(doc,encoding='utf-8',xml_declaration=True)
        prior=ET.fromstring(files[name])
        # Every element outside the specified panels must remain identical.
        for tree in (doc,prior):
            for node in tree.iter():
                if node.get('id') in {'block-H','block-D','block-E','block-plot-d','block-plot-e','block-plot-f'}:node.clear()
        assert ET.tostring(prior)==ET.tostring(doc)
        ids={n.get('id') for n in ET.fromstring(svg_data).iter()}
        for n in ET.fromstring(svg_data).iter():
            for k,r in n.attrib.items():
                if k.endswith('href') and r.startswith('#'):assert r[1:] in ids,r
        payload[name+'.svg']=svg_data
        payload[name+'.png']=png(svg_data,width)
        print(name,len(svg_data),len(payload[name+'.png']),flush=True)
    main=legend('main')
    alt=legend('alternative')
    details=(v/'legend.md').read_text('utf8').split('## Figure 1 · Delay conditioning')[1].split('## Figure 2')[0]
    methods=alt.split('## Shared block analysis')[1].split('For the early test in E,')[0]
    first=('# Alternative Figure 1 | Delay conditioning\n\nReview candidate · 29 December 2026\n\n'
        '[Figure 1](Figure-1.svg) · [Preview](Figure-1.png) · [Trace companion](Figure-2-alternative-legend.md)\n\n'
        'Standard Delay in H uses the same ±0.30 display limits as the Figure 2 block plots. '
        'The MK-801 dose comparison in J retains its ±0.40 limits.\n'+details+
        '## Shared block analysis\n'+methods.replace('Edge triangles','In H, edge triangles')+
        '\nFor the corresponding trial model in I, see [main Figure 2G](Figure-2-legend.md).\n')
    for name,text in [('Figure-1',first),('Figure-2',main),('Figure-2-alternative',alt)]:
        payload[name+'-legend.md']=text.encode()
    payload['README.md']=("""# Delay and Trace conditioning · 29 December 2026

Review drafts with a common Δ log vigor scale from −0.30 to +0.30 in the three block comparisons. Triangles mark observations beyond the axis. Counts appear when several observations share an edge. Fitting and tests retain full precision.

| Layout | Changed panels | Editable artwork | Legend |
|---|---|---|---|
| [Main Figure 2](Figure-2.png) | D, E, F | [SVG](Figure-2.svg) | [Methods](Figure-2-legend.md) |
| [Alternative Figure 2](Figure-2-alternative.png) | D, E | [SVG](Figure-2-alternative.svg) | [Methods](Figure-2-alternative-legend.md) |
| [Alternative Figure 1](Figure-1.png) | H | [SVG](Figure-1.svg) | [Methods](Figure-1-legend.md) |

The two Figure 2 layouts retain the corrected full-reinforcement cohort. Figure 1J retains the MK-801 dose comparison. [Analysis and trial contrasts](<../../../Figures/figure-02/assembly/studies/figure-02-full-reinforcement-20261228-v01/README.md>) · [Provenance and edge counts](manifest.json)
""").encode()
    for name,b in payload.items():
        if not name.endswith('.md'):continue
        for link in re.findall(r'\]\((.*?)\)',b.decode()):
            ref=link.strip('<>').split('#')[0]
            if ref!="manifest.json" and ref not in payload:assert local(Path(os.path.normpath(OUT/ref))).is_file(),ref
    assert styles==frozen()
    assert sha(a/'manifest.json')==pop.ART_SHA and sha(v/'manifest.json')==sources['inputs'][str(v/'manifest.json')]
    manifest=dict(version=OUT.name,entry='README.md',utc=datetime.now(timezone.utc).isoformat(),
        status='Display revision for review. No freeze, publication or statistical change.',
        inputs={str(p):sha(p) for p in (a/'manifest.json',v/'manifest.json',pop.RUN/'manifest.json',Path(__file__).absolute())},
        analysis=pop.VERSION,renderer='sharp 0.35.5, 300 dpi at original widths. Figure 1 uses the verified v12 preview outside H.',
        verified='Original fish and summary coordinates checked against corrected tables. All other SVG groups unchanged.',
        frozen_style_sources=styles,limits=[-.30,.30],edge_counts=changes,
        files={k:hashlib.sha256(b).hexdigest() for k,b in payload.items()})
    # A compact native-size preview of the requested row in the main layout.
    from PIL import Image
    from io import BytesIO
    preview=BytesIO()
    Image.open(BytesIO(payload['Figure-2.png'])).crop((0,421,1308,716)).save(preview,format='PNG')
    payload['Figure-2-blocks.png']=preview.getvalue()
    manifest['files']['Figure-2-blocks.png']=hashlib.sha256(preview.getvalue()).hexdigest()
    return payload,manifest

def save():
    if OUT.exists():raise FileExistsError(OUT)
    payload,manifest=build()
    OUT.mkdir()
    for name,data in payload.items():
        with local(OUT/name).open('xb') as f:f.write(data)
        assert sha(OUT/name)==manifest['files'][name]
    with local(OUT/'manifest.json').open('x',encoding='utf8') as f:json.dump(manifest,f,indent=2)
    assert read(OUT/'manifest.json')==manifest
    print(OUT,sha(OUT/'manifest.json'))
if __name__=='__main__':save()
