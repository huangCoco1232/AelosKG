"""Render each real RDF snapshot. Run with the Smalltalk-KG environment."""
from pathlib import Path
import sys
from rdflib import Dataset, Namespace
from PIL import Image, ImageDraw, ImageFont

root=Path(sys.argv[1])
ex=Namespace("https://example.org/kg#")
ink="#142F46"
teal="#096C63"
def render(path):
    graph=Dataset(default_union=True)
    graph.parse(path,format="nquads")
    rows=sorted((graph.value(e,ex.validFrom).toPython(),u,e,graph.value(e,ex.aboutTopic))
                for u,e in graph.subject_objects(ex.hasEpisode) if str(u).startswith("urn:kg:person:"))
    topics=list(dict.fromkeys(r[3] for r in rows))
    count=len(list(graph.quads((None,None,None,None))))
    image=Image.new("RGB",(1600,1010),"#F7F9FA")
    draw=ImageDraw.Draw(image)
    def label(x,y,s,size=24,color=ink,bold=False):
        name="Arial Bold.ttf" if bold else "Arial.ttf"
        font=ImageFont.truetype("/System/Library/Fonts/Supplemental/"+name,size)
        draw.text((x,y),s,font=font,fill=color,anchor="lm")
    def box(x,y,w,bg):
        draw.rounded_rectangle((x,y-48,x+w,y+48),16,fill=bg)
    def arrow(x,y,a,b):
        draw.line((x,y,a-22,b,a-12,b),fill="#74969F",width=3)
        draw.polygon([(a,b),(a-14,b-7),(a-14,b+7)],fill="#74969F")
    label(60,55,"EXP-035    /    SMALLTALK-KG",22,teal,True)
    label(60,115,"Conversation memory   ·   Day "+path.stem[-2:],46,ink,True)
    label(60,174,f"{len(rows)} episodes     /     {len(topics)} topics     /     {len(set(graph.objects(None,ex.hasStableFact)))} stable facts     /     {count} RDF quads",26)
    for x,s in [(60,"PERSON"),(555,"EPISODE"),(1205,"TOPIC")]:
        label(x,235,s,20,teal,True)
    label(337,235,"hasEpisode",20)
    label(986,235,"aboutTopic",20)
    pos={t:sum(320+110*i for i,r in enumerate(rows) if r[3]==t)/sum(r[3]==t for r in rows) for t in topics}
    center=320+55*(len(rows)-1)
    for i,(date,user,event,topic) in enumerate(rows):
        y=320+i*110
        arrow(300,center,555,y)
        arrow(950,y,1205,pos[topic])
        box(555,y,395,"#E1EBF7")
        label(578,y-15,f"Day {(date-rows[0][0]).days+1:02}    {date:%d %b %Y}",25,ink,True)
        label(578,y+20,str(graph.value(event,ex.episodeId)),21)
    box(60,center,240,ink)
    label(91,center,str(user).split(":")[-1],31,"white",True)
    for topic,y in pos.items():
        box(1205,y,330,"#D6EEE7")
        label(1230,y,str(topic).split(":")[-1],29,teal,True)
    label(60,955,"RDF projection: person, episodes and topics. Literal attributes and derived views are available in the source files.",21)
    image.save(path.with_suffix(".png"))
    if path.stem=="day30":
        graph.serialize(destination=str(root/"day30.trig"),format="trig")
        check=Dataset()
        check.parse(root/"day30.trig",format="trig")
        assert set(graph.quads((None,None,None,None)))==set(check.quads((None,None,None,None)))
for path in sorted(root.glob("day*.nq")):
    render(path)
