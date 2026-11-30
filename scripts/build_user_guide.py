"""Build the code-grounded illustrated operator guide with bundled Python dependencies."""
from pathlib import Path
import importlib.util
import json
import math
import sys
import textwrap
from io import BytesIO
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'docs/user-guide/illustrations'
DEST = ROOT / 'web/public/guides/Track2_User_Guide.docx'
ASSETS.mkdir(parents=True, exist_ok=True)
DEST.parent.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location('content', ROOT / 'docs/user-guide/content.py')
content = importlib.util.module_from_spec(spec)
spec.loader.exec_module(content)

INK = '#202C38'
MUTED = '#536477'
BLUE = '#245D80'
PALE = '#EAF2F7'
GREEN = '#168452'
RED = '#C13645'
AMBER = '#A66408'
LINE = '#CED8DE'
BG = '#F7F9FB'
FONT = 'C:/Windows/Fonts/segoeui.ttf'
BOLD = 'C:/Windows/Fonts/segoeuib.ttf'

@lru_cache(maxsize=64)
def font(size=28, bold=False):
    return ImageFont.truetype(BytesIO(Path(BOLD if bold else FONT).read_bytes()), size)

class Figure:
    def __init__(self, title, h=490):
        self.im = Image.new('RGB', (1500,h), BG)
        self.d = ImageDraw.Draw(self.im)
        self.text((32,20), title, 31, True)
        self.d.line((32,67,1468,67), fill=LINE, width=2)
    def text(self, xy, value, size=28, bold=False, color=INK):
        self.d.text(xy, str(value), font=font(size,bold), fill=color, spacing=8)
    def wrap(self, text, width, size=28, bold=False):
        lines=[]
        for para in str(text).split('\n'):
            line=''
            for word in para.split():
                trial=(line+' '+word).strip()
                if self.d.textlength(trial,font=font(size,bold)) > width and line:
                    lines.append(line);line=word
                else:line=trial
            lines.append(line)
        return '\n'.join(lines)
    def box(self,x,y,w,h,title,body='',fill='white',color=BLUE):
        self.d.rounded_rectangle((x,y,x+w,y+h),radius=12,fill=fill,outline=LINE,width=2)
        self.d.rectangle((x,y+12,x+6,y+h-12),fill=color)
        title_lines=self.wrap(title,w-38,29,True)
        self.text((x+20,y+16),title_lines,29,True,color)
        if body:self.text((x+20,y+26+38*len(title_lines.splitlines())),self.wrap(body,w-38,26),26,color=MUTED)
    def arrow(self,a,b,color=BLUE):
        self.d.line((*a,*b),fill=color,width=4)
        angle=math.atan2(b[1]-a[1],b[0]-a[0])
        pts=[b,(b[0]-17*math.cos(angle-.5),b[1]-17*math.sin(angle-.5)),(b[0]-17*math.cos(angle+.5),b[1]-17*math.sin(angle+.5))]
        self.d.polygon(pts,fill=color)
    def pill(self,x,y,text,color=GREEN,w=None):
        w=w or int(self.d.textlength(text,font=font(25,True)))+34
        self.d.rounded_rectangle((x,y,x+w,y+43),radius=21,fill=color)
        self.text((x+17,y+3),text,25,True,'white')
    def table(self,headers,rows,x=32,y=95,widths=None,rowh=58):
        widths=widths or [1436/len(headers)]*len(headers)
        self.d.rectangle((x,y,x+sum(widths),y+rowh),fill=PALE)
        for i,row in enumerate([headers]+rows):
            xx=x
            for value,w in zip(row,widths):
                self.text((xx+12,y+i*rowh+12),value,25,i==0)
                xx+=w
            self.d.line((x,y+(i+1)*rowh,x+sum(widths),y+(i+1)*rowh),fill=LINE,width=2)
    def save(self,key):
        self.im.save(ASSETS/f'{key}.png')
        print(f'Illustration: {key}', flush=True)

def figures():
    f=Figure('The normal operator workflow',520)
    items=[('1  Collect','SQL frames → labelled S3 data'),('2  Prepare','Sources → central store → dataset'),('3  Train','Starting weights → saved variants'),('4  Review','Recorded scores and shared evaluation'),('5  Export','Selected models + data + metadata')]
    for i,(a,b) in enumerate(items):
        x=32+i*291;f.box(x,110,266,230,a,b)
        if i<4:f.arrow((x+267,224),(x+288,224))
    f.text((40,390),'Save settings first. Submit work explicitly. Check the completed record.',29,True)
    f.text((40,443),'The worker can continue with the page closed while its services remain available.',26,color=MUTED);f.save('workflow')

    f=Figure('Illustrated saved settings bar',370)
    for x,w,t in [(32,110,'New'),(162,540,'Save as  [ helmet_training_AT ]'),(722,130,'Save'),(872,440,'Loaded  helmet_training_AT'),(1330,138,'Load')]:
        f.box(x,105,w,90,t,fill=PALE if t=='Save' else 'white')
    f.text((40,235),'1  Select the named setup',29,True);f.text((550,235),'2  Make changes',29,True);f.text((1000,235),'3  Save and verify',29,True)
    f.text((40,300),'A saved configuration is not a frozen dataset or a trained model.',27,color=MUTED);f.save('savebar')

    f=Figure('From original files to a recorded run',430)
    for i,(a,b) in enumerate([('Source folders','Images + label text files'),('Central store','Durable preserved objects'),('Dataset version','Recorded members + split'),('Run and models','Variants + results + registry IDs')]):
        x=32+365*i;f.box(x,105,335,205,a,b)
        if i<3:f.arrow((x+337,205),(x+361,205))
    f.text((40,350),'SQL records the selection and references. Storage holds the image and label bytes.',27,color=MUTED);f.save('objects')

    f=Figure('SQL Query  •  simplified interface',490)
    f.box(32,93,690,100,'Choose the frames','Database → class → frame scope')
    f.box(750,93,718,100,'Settings and schedule','Named preset → Save → scheduled checks')
    for i in range(5):
        x=32+i*291;f.d.rounded_rectangle((x,222,x+265,360),radius=8,fill='#DEE7EC')
        f.d.rectangle((x+55,245,x+145,330),outline=GREEN,width=4)
        f.text((x+15,370),f'Frame {i+1}  /  labels',24)
    f.text((40,435),'Check the overlays and eligible counts before copying frames.',28,True);f.save('sql')

    f=Figure('Two ways to collect SQL frames',470)
    f.box(32,95,690,150,'Manual pull','Current selected frames and destination')
    f.box(750,95,718,150,'Check now or scheduled check','Saved sensor settings; pull missing files')
    f.text((45,285),'Example progress  •  copying images and labels',27,True)
    f.d.rounded_rectangle((45,335,1450,359),radius=12,fill=LINE);f.d.rounded_rectangle((45,335,888,359),radius=12,fill=GREEN)
    f.text((45,385),'600 / 1,000 processed',27);f.text((850,385),'Started 09:00 SGT  •  elapsed 2 min',27)
    f.save('pullprogress')

    f=Figure('Keep each image paired with its label',400)
    f.box(32,100,660,145,'images/train/frame001.jpg','The picture used for training')
    f.box(808,100,660,145,'labels/train/frame001.txt','0  0.50  0.40  0.20  0.30')
    f.arrow((705,170),(795,170))
    f.text((40,295),'Same stem. Same split. Numeric ID interpreted through data.yaml.',28,True)
    f.text((40,345),'An intentional empty background label is different from a missing label.',26,color=MUTED);f.save('pairs')

    f=Figure('Combine data sources  •  two different storage roles',490)
    for i,(t,b) in enumerate([('Selected folders','Train + validation pairs'),('Golden source','Curated split'),('Pulled weeks','Capture-dated data')]):f.box(32,90+i*120,370,105,t,b)
    f.box(550,150,380,210,'Central store','Durable data and replay objects',fill=PALE)
    f.box(1070,150,398,210,'Working copy','Retention + class mapping → training inputs')
    for y in [143,263,383]:f.arrow((410,y),(540,255))
    f.arrow((940,255),(1060,255));f.save('central')

    f=Figure('Example  •  Week 1 ends on 20 March 2026',450)
    vals=[('week_1','On or before 20 Mar'),('week_2','21–27 Mar'),('week_3','28 Mar–3 Apr'),('week_4','4–10 Apr')]
    for i,(a,b) in enumerate(vals):f.box(32+365*i,110,335,150,a,b,fill=PALE if i==0 else 'white')
    f.arrow((40,300),(1450,300))
    f.text((40,350),'Capture on 25 March → week_2, even when copied in November.',29,True)
    f.text((40,399),'Illustrative 7-day intervals. Existing filed objects do not move automatically.',25,color=MUTED);f.save('weeks')

    f=Figure('Example  •  10 percent compounding decay before floors',460)
    for i,(label,value) in enumerate([('Newest week',1),('One older',.9),('Two older',.81),('Three older',.729)]):
        y=100+i*76;f.text((40,y),label,27)
        f.d.rounded_rectangle((350,y+6,1370,y+41),radius=9,fill=LINE)
        f.d.rounded_rectangle((350,y+6,350+1020*value,y+41),radius=9,fill=BLUE)
        f.text((1390,y),f'{value*100:g}%',25)
    f.text((40,417),'Newest full-strength window and minimum floors change the final retained counts.',25,color=MUTED);f.save('retention')

    f=Figure('Dataset classes and source checks  •  example',430)
    f.text((40,92),'Expected:  0 helmet   1 gloves   2 person',27,True)
    f.table(['Source','Classes or evidence','Check'],[['Source A','0 helmet   1 gloves   2 person','Match'],['Source B','0 person   1 helmet','Review mapping'],['Golden source','IDs found: 0, 2; no YAML','Names unverified']],y=150,widths=[350,720,366])
    f.text((40,398),'Numbers in labels do not prove the names of the objects.',25,color=MUTED);f.save('classcheck')

    f=Figure('Example class remapping  •  only rebuilt copies change',450)
    f.table(['Source ID and name','Target ID and name','Result'],[['0 person','2 person','Class ID rewritten to 2'],['1 helmet','0 helmet','Class ID rewritten to 0'],['2 unused','Blank','Stops if a label uses ID 2']],widths=[470,470,496])
    f.text((40,365),'Save class mappings → verify named setup → combine again',29,True)
    f.text((40,413),'Original source labels are preserved.',26,color=MUTED);f.save('mapping')

    f=Figure('Starting model, trained variants and comparison baseline',510)
    f.box(32,100,390,155,'Starting checkpoint','Shared starting weights')
    f.box(560,95,400,130,'Variant Epoch1','Trained model version')
    f.box(560,260,400,130,'Variant Epoch50','Another trained version')
    f.arrow((432,170),(550,150));f.arrow((432,200),(550,315))
    f.box(1080,100,390,290,'Named baseline registry','FAKECAD IT BASELINE\nFixed comparison weights',fill=PALE)
    f.text((40,445),'Training Model Name determines output registry. Baseline registry stays separate.',27,True);f.save('registries')

    f=Figure('Checkpoint import  •  choose how to define the target classes',450)
    f.box(32,100,400,235,'1  Read checkpoint','PC upload, S3 file or stock model')
    f.box(555,100,400,235,'2  Choose classes','Checkpoint classes OR selected Data Preparation classes')
    f.box(1070,100,398,235,'3  Register Model Name','Name the training target and select its starting version')
    f.arrow((440,220),(545,220));f.arrow((963,220),(1060,220))
    f.text((40,388),'Changing target names requires training; it does not teach the existing weights.',27,True);f.save('import')

    f=Figure('A fresh dataset and a replayed dataset',460)
    f.box(32,105,690,220,'Fresh preparation','Current saved sources\nCurrent selection and retention\nNew recorded dataset version')
    f.box(750,105,718,220,'Saved SQL dataset','Recorded member list and split\nPreserved image and label objects\nRecreated working inputs')
    f.text((40,380),'Both paths preserve the dataset used by the run before its variants train.',28,True);f.save('replay')

    f=Figure('Saved variants  •  example of one experiment',430)
    f.table(['Select','Variant','Epochs','Batch','Starting model'],[['Yes','Epoch1','1','16','Same registered version'],['Yes','Epoch50','50','16','Same registered version']],widths=[140,330,220,220,526])
    f.text((40,315),'One selected row = one trained model. Several selected rows = several models.',27,True)
    f.text((40,370),'Save each variant before Add to Queue. Each starts independently.',27,color=MUTED);f.save('variants')

    f=Figure('Example queue progress  •  percentage belongs to each step',510)
    for i,(label,pct,state,col) in enumerate([('Prepare and preserve data',1,'Complete',GREEN),('Train Epoch1',1,'Succeeded',GREEN),('Train Epoch50',.24,'Running',AMBER),('Compare models',0,'Waiting',AMBER)]):
        y=105+i*85;f.text((40,y),label,28)
        f.d.rounded_rectangle((570,y+7,1180,y+33),radius=13,fill=LINE)
        if pct:f.d.rounded_rectangle((570,y+7,570+610*pct,y+33),radius=13,fill=col)
        f.pill(1210,y-3,state,col)
    f.text((40,455),'A completed preparation bar is not a completed training run.',27,True);f.save('queue')

    f=Figure('Three independent automation triggers',430)
    for i,(a,b) in enumerate([('SQL check schedule','Find eligible frames and pull missing files'),('Training schedule','Prepare shared data and queue saved variants'),('Export trigger','Package an eligible completed run or scheduled best model')]):
        f.box(32+485*i,105,455,220,a,b,fill=PALE if i==1 else 'white')
    f.text((40,375),'Save each owning page. Verify the next event and the last result.',28,True);f.save('schedules')

    f=Figure('History  •  one run groups the models',440)
    f.pill(40,98,'Succeeded');f.text((240,102),'Run 105  •  two variants  •  latest first',28,True)
    f.table(['Model or variant','Epochs','Registry identity'],[['Epoch1','1','Training registry / v8'],['Epoch50','50','Training registry / v9'],['FAKECAD IT BASELINE','N/A','Separate baseline registry / v1']],y=170,widths=[550,230,656])
    f.save('history')

    f=Figure('Example recorded mAP50 to 95 scores  •  not a live result',440)
    for i,(label,value,col) in enumerate([('Baseline',None,BLUE),('Epoch1',.14,'#D27C0A'),('Epoch50',.42,GREEN)]):
        y=100+i*90;f.text((40,y),label,29,True)
        if value is None:f.text((380,y),'Not measured',28,color=MUTED)
        else:
            f.d.rounded_rectangle((380,y+4,1350,y+39),radius=8,fill=LINE)
            f.d.rounded_rectangle((380,y+4,380+970*value,y+39),radius=8,fill=col)
            f.text((1370,y),f'{value*100:.0f}%',26)
    f.text((40,382),'Scale 0–100%. Compare only equivalent data and class sets for fair conclusions.',26,color=MUTED);f.save('scores')

    f=Figure('Example comparison compatibility check',425)
    f.d.rectangle((32,100,1468,355),fill='#FFF1F4',outline=RED,width=2)
    f.table(['Dataset class ID','Model class ID and name','Difference'],[['0 / helmet','Missing','Missing from model'],['1 / gloves','Missing','Missing from model'],['2 / person','0 / person','Different ID; remapped']],x=40,y=105,widths=[420,550,458])
    f.text((40,375),'The names must be supported. Numeric order alone can be remapped.',27,True);f.save('compatibility')

    f=Figure('One experiment package  •  selected models share the data',470)
    f.box(32,100,550,265,'Run package','models/  selected checkpoints\ndata/  one shared dataset\nmetadata/  settings and provenance\nmanifest  included and missing files')
    f.box(740,100,728,115,'Review first','Availability, missing files and estimated size')
    f.box(740,260,728,105,'Generate and verify','ZIP download or final S3 folder / artifact')
    f.arrow((590,220),(730,160));f.arrow((1100,224),(1100,250))
    f.text((40,414),'Diagram shows logical contents; exact filenames depend on the export options.',25,color=MUTED);f.save('package')

    f=Figure('Checkpoint Viewer  •  inspect without registering',420)
    f.box(32,100,470,240,'Choose a checkpoint','From my PC\nFrom S3 bucket\nRegistered model')
    f.arrow((512,215),(625,215))
    f.table(['Class ID','Class name'],[['0','helmet'],['1','gloves'],['2','person']],x=640,y=100,widths=[250,560])
    f.text((40,370),'Inspect checkpoint reads classes and metadata. It does not start training.',27,True);f.save('checkpoint')

def shade(cell,color):
    tcPr=cell._tc.get_or_add_tcPr(); node=OxmlElement('w:shd');node.set(qn('w:fill'),color);tcPr.append(node)

def build():
    if '--regenerate-illustrations' in sys.argv:
        figures()
    doc=Document()
    sec=doc.sections[0];sec.page_width=Inches(8.27);sec.page_height=Inches(11.69)
    sec.top_margin=Inches(.63);sec.bottom_margin=Inches(.62);sec.left_margin=Inches(.65);sec.right_margin=Inches(.65)
    sec.header_distance=Inches(.25);sec.footer_distance=Inches(.25)
    for name in ['Normal','Body Text','List Number','List Bullet']:
        st=doc.styles[name];st.font.name='Segoe UI';st.font.size=Pt(10.5)
        st.paragraph_format.space_after=Pt(6);st.paragraph_format.line_spacing=1.08
    for name,size in [('Title',30),('Heading 1',22),('Heading 2',12)]:
        st=doc.styles[name];st.font.name='Segoe UI';st.font.size=Pt(size);st.font.color.rgb=RGBColor.from_string('202C38')
        st.font.bold=True;st.paragraph_format.space_before=Pt(7);st.paragraph_format.space_after=Pt(8)
    doc.styles['Title'].font.color.rgb=RGBColor(0,0,0)
    header=sec.header.paragraphs[0];header.text='TRACK2  /  OPERATOR GUIDE';header.style='Caption';header.runs[0].font.size=Pt(8);header.runs[0].font.color.rgb=RGBColor.from_string('536477')
    footer=sec.footer.paragraphs[0];footer.text='30 November 2026     •     Code derived illustrations                                      '
    footer.runs[0].font.size=Pt(8)
    fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
    doc.core_properties.title='Track2 User Guide';doc.core_properties.subject='Illustrated operational guide to Track2'
    doc.core_properties.author='Track2 project';doc.core_properties.keywords='Track2, user guide, training, datasets, baseline, export'
    for i,pg in enumerate(content.PAGES):
        if i:doc.add_page_break()
        p=doc.add_paragraph(pg['title'],'Title' if i==0 else 'Heading 1')
        bookmark=OxmlElement('w:bookmarkStart');bookmark.set(qn('w:id'),str(i+1));bookmark.set(qn('w:name'),f'chapter_{i+1}');p._p.insert(0,bookmark)
        end=OxmlElement('w:bookmarkEnd');end.set(qn('w:id'),str(i+1));p._p.append(end)
        doc.add_paragraph(pg['intro'])
        if pg['visual']:
            p=doc.add_paragraph();p.paragraph_format.space_after=Pt(7)
            picture=p.add_run().add_picture(str(ASSETS/f"{pg['visual']}.png"),width=Inches(6.94))
            picture._inline.docPr.set('descr',f"Code-derived illustration for {pg['title']}. Sample data, not a live screenshot.")
        for j,step in enumerate(pg['steps'],1):
            p=doc.add_paragraph();p.paragraph_format.left_indent=Inches(.21);p.paragraph_format.first_line_indent=Inches(-.21)
            p.add_run(f'{j}.  ').bold=True;p.add_run(step)
        if pg['table']:
            headers,rows=pg['table'];table=doc.add_table(rows=1,cols=len(headers));table.autofit=False
            for c,h in zip(table.rows[0].cells,headers):c.text=h;shade(c,'EAF2F7')
            rep=OxmlElement('w:tblHeader');table.rows[0]._tr.get_or_add_trPr().append(rep)
            for row in rows:
                for c,value in zip(table.add_row().cells,row):c.text=value
            if len(headers)==2:widths=[2.0,4.94]
            else:widths=[1.55,2.65,2.74]
            for row in table.rows:
                cannot=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(cannot)
                for j,c in enumerate(row.cells):
                    c.width=Inches(widths[j])
                    for p in c.paragraphs:
                        p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(2);p.paragraph_format.line_spacing=1.02
                        for r in p.runs:r.font.size=Pt(9.5)
            for c in table.rows[0].cells:
                for r in c.paragraphs[0].runs:r.bold=True
            doc.add_paragraph().paragraph_format.space_after=Pt(1)
        for title,body in pg['sections']:
            doc.add_paragraph(title,'Heading 2');doc.add_paragraph(body)
        if pg['note']:
            p=doc.add_paragraph();p.paragraph_format.space_before=Pt(5)
            pp=p._p.get_or_add_pPr();sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'F0F5F8');pp.append(sh)
            p.add_run('Remember  ').bold=True;p.add_run(pg['note'])
    doc.save(DEST)
    (ROOT/'docs/user-guide/chapter_sources.json').write_text(json.dumps([{'page':i+1,'title':p['title'],'sources':p['sources']} for i,p in enumerate(content.PAGES)],indent=2),encoding='utf-8')
    print(f'Built {len(content.PAGES)} planned pages and {len(list(ASSETS.glob("*.png")))} illustrations: {DEST}')

if __name__=='__main__':build()
