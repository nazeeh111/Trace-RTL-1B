"""Render a silent walkthrough from the archived run, using actual proof logs."""
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff,subprocess,json
from pathlib import Path
p=Path('results/example')
r=json.loads((p/'report.json').read_text())
assert r['accepted']
a,b=r['recheck']['gold'],r['recheck']['gate']
def proof(file,needle):
    return next(l.strip() for l in (p/file).read_text().splitlines() if needle in l)
slides=[
('A five-bit multiplier', ['python3 optimize.py example.v run --contract binary-2ns','',*Path('example.v').read_text().splitlines()],'Only binary inputs. No state, clock or reset.'),
('Share one multiplier',[(p/'gold.v').read_text().splitlines()[1],(p/'gate.v').read_text().splitlines()[1],'','Action 3 failed SAT. Its witness is saved.'],'The pilot ranks fixed rewrites. It does not generate RTL.'),
('Verify the selected RTL',[proof('sat.log','SUCCESS!'),proof('eqy.log','Successfully proved designs equivalent').split('] ')[-1],'Icarus exhaustive simulation   '+proof('simulation.log','PASS')],'A fresh directory repeats synthesis and timing before acceptance.'),
('Check the timing budget',['                     Original      Selected',f"Cell area (um²)      {a['area']:8.3f}      {b['area']:8.3f}",f"Max slack (ns)       {a['slack_ns']:8.5f}      {b['slack_ns']:8.5f}",'',f"Area saved           {100*(1-b['area']/a['area']):.2f}%"],'Nangate45 estimate at 2 ns. No placement or routing.'),
('Where it stops',['RTL-OPT             40 / 40 unchanged','Yosys simple        86 / 86 unchanged','','No gain beyond the fixed rule on the synthetic test.'],'35,136 parameters  /  CPU pilot  /  No 1B checkpoint')]
def font(n): return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',n)
proc=subprocess.Popen([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','2','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart','demo.mp4'],stdin=subprocess.PIPE)
for i,(title,lines,note) in enumerate(slides):
    img=Image.new('RGB',(1280,720),'#101927')
    draw=ImageDraw.Draw(img)
    for y,text,size,color in [(62,f'RTL   /   PILOT                                     0{i+1} / 05',23,'#76eac8'),(135,title,52,'white'),(598,note,23,'#76eac8')]+[(270+j*48,line,27,'#d8e6fa') for j,line in enumerate(lines)]:
        assert draw.textlength(text,font=font(size))<1140,text
        draw.text((70,y),text,font=font(size),fill=color)
    for _ in range(10):proc.stdin.write(img.tobytes())
proc.stdin.close()
assert proc.wait()==0
