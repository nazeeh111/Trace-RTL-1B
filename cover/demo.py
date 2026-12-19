"""Render a concise guide from the measured CPU results."""
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff,subprocess,json
from pathlib import Path
read=lambda p:json.loads(Path(p).read_text())
r=read('replay.json')
g=read('routes.json')['or1200_reg2mem']
s=read('results.json')
slides=[
('A CPU logic experiment','01   /   FROZEN TRANSFER',
['Nine blocks from four CPU projects','42 synthetic circuits for training and validation','','Score each polarity of an internal signal.','Charge a shared gate only once.']),
('Can we ship the rewritten RTL?','02   /   ACCEPTANCE',
['Prove all binary inputs with ABC and EQY.','Run identical synthesis on the new equations.','','Reject unresolved endpoints or negative slack.','Keep the source whenever evidence is missing.']),
('Savings after RTL resynthesis','03   /   RELATIVE TO DEFAULT SYNTHESIS',
[(label,1-r[k]['q8']['candidate']['area']/s[k]['abc']['area']) for label,k in [('Decode','id'),('Branch','hazard3_branchcmp'),('Reg to memory','or1200_reg2mem')]]),
('Where the model lost','04   /   INSTRUCTION DECODER',
['Mapped cell area in square micrometers','',f"Default           {s['id']['abc']['area']:.3f}",f"Frozen model      {r['id']['q8']['candidate']['area']:.3f}",f"Untrained mapper  {r['id']['flow']['candidate']['area']:.3f}"]),
('Detailed routing','05   /   OR1200 REGISTER TO MEMORY',
[(label,g[k]) for label,k in [('Default','abc'),('Untrained','flow'),('Learned','42')]]),
('Six originals retained','06   /   ALL NINE BLOCKS',
['The ALU and execution unit miss timing.','The shifter gain disappears on resynthesis.','','Mean saving over default              1.13%','Mean saving over best ABC control      0.58%'])]
def font(n):return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',n)
proc=subprocess.Popen([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','6','-i','-','-threads','2','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart','walkthrough.mp4'],stdin=subprocess.PIPE)
for i,(title,brow,lines) in enumerate(slides):
    for frame in range(36):
        im=Image.new('RGB',(1280,720),'#0b1721')
        draw=ImageDraw.Draw(im)
        def line(x,y,text,size,color='#e4ecf5'):
            assert x+draw.textlength(text,font=font(size))<1240
            draw.text((x,y),text,font=font(size),fill=color)
        mint='#7fe8c6'
        line(70,63,brow,24,mint)
        line(70,127,title,50)
        for j,text in enumerate(lines):
            y=250+j*58
            if i in [2,4]:
                label,val=text
                line(70,y,label,27)
                w=val*6800 if i==2 else val['area']*3.5
                draw.rectangle([380,y+3,380+w*min(1,(frame+1)/9),y+26],fill=mint if j==2 else '#638cb6')
                line(945 if i==2 else 860,y,f'{val:.2%}' if i==2 else f"{val['area']} µm²   {val['slack_ns']:.3f} ns",24)
            else:line(70,y,text,32)
        line(70,606,['132 neural parameters  /  CPU training','Nangate45  /  OpenROAD virtual clock 2 ns','Three wins  /  six fallbacks','One proposal per policy','Direct cell cover  /  area and worst setup slack','Independent block tests  /  no silicon measurements'][i],23,mint)
        draw.rectangle([70,675,70+1140*(i*36+frame+1)/216,679],fill=mint)
        proc.stdin.write(im.tobytes())
proc.stdin.close()
assert proc.wait()==0
