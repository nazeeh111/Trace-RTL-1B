"""Render the recorded gate decisions and physical comparisons."""
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff,subprocess,json
from pathlib import Path
read=lambda p:json.loads(Path(p).read_text())
run=read('receipts/cli-check.txt')
assert run['accepted']
s=read('summary.json')['OpenTitan']
ctx=read('intervention.json')
slides=[
('A gate at a time','01   /   DESIGN SPACE',
['Choose two live signals and create their XOR.','A gate can serve several outputs at once.','','Training compares 12 choices per state.','Each choice gets three simulated completions.']),
('Does context change a choice?','02   /   CONTROLLED TEST',
['Keep the two competing pairs fixed.','Change only the other live wires.','',f"Local features        {ctx['local-11']['strong_accuracy']:.2%} correct",f"Full features         {ctx['full-11']['strong_accuracy']:.2%} correct"]),
('Mapped area savings','03   /   ELEVEN OPENTITAN ENCODERS',
[(label,s[k]['macro_gain']) for label,k in [('Coding agent','agent'),('Fixed sharing','contain'),('2,048 restarts','restart2048'),('Rollout policy','teacher'),('Learned policy','full-11')]]),
('Check every output','04   /   OPENPOWER A2O SYNDROME',
['72 input bits, 8 parity checks','Affine forms match for every binary input.','',f"Independent simulation     {run['repeat']['full-11']['vectors']} patterns",'Fresh remapping            PASS']),
('After detailed routing','05   /   CELL AREA AND WORST SETUP SLACK',
[(label,read('routed/a2o_syndrome72/'+k+'.json')) for label,k in [('Native','native'),('Agent','agent'),('Fixed','contain'),('2,048 restarts','restart2048'),('Learned','full-11')]]),
('Where the result holds','06   /   INDEPENDENT COMPARISON',
['Five distinct external parity blocks','against 2,048 random greedy restarts','','2 wins, both on A2O     /     3 ties','1.62% smaller on average'])]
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
                w=val*2900 if i==2 else val['area']*1.2
                draw.rectangle([380,y+3,380+w*min(1,(frame+1)/9),y+26],fill=mint if j==4 else '#638cb6')
                line(945 if i==2 else 860,y,f'{val:.2%}' if i==2 else f"{val['area']} µm²   {val['slack_ns']:.3f} ns",24)
            else:line(70,y,text,32)
        line(70,606,['4,225 learned parameters  /  CPU only','3,334 cases with a gap of at least half a gate','One final mapping per policy  /  unequal search time','Source and mapped netlists checked independently','OpenRCX extraction  /  no silicon measurement','These are blocks within larger designs.'][i],23,mint)
        draw.rectangle([70,675,70+1140*(i*36+frame+1)/216,679],fill=mint)
        proc.stdin.write(im.tobytes())
proc.stdin.close()
assert proc.wait()==0
