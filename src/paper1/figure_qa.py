"""Automatic export checks; visual inspection remains a separate requirement."""
from pathlib import Path
import json
import subprocess
import sys
import pymupdf
from PIL import Image
from .io import ROOT,read,write_json

def audit(figdir,source=None):
    figdir=Path(figdir);results=[];source_ok=True
    for p in sorted(figdir.rglob('*.pdf')):
        if p.name=='figure_atlas.pdf':continue
        with pymupdf.open(p) as doc:
            page=doc[0];sizes=[]
            for block in page.get_text('dict')['blocks']:
                for line in block.get('lines',[]):sizes.extend(span['size'] for span in line.get('spans',[]) if span.get('text','').strip())
            results.append({'file':p.relative_to(figdir).as_posix(),'editable_text':bool(sizes),'minimum_font_pt':min(sizes) if sizes else None,
                            'font_floor_pass':bool(sizes) and min(sizes)>=4.99,'width_mm':page.rect.width*25.4/72,'height_mm':page.rect.height*25.4/72})
        if p.with_suffix('.svg').exists():
            results[-1]['editable_svg']='<text' in p.with_suffix('.svg').read_text(encoding='utf-8')
        for ext,expected in [('png',300),('tiff',600)]:
            if p.with_suffix('.'+ext).exists():
                with Image.open(p.with_suffix('.'+ext)) as image:
                    results[-1][ext+'_dpi_pass']=all(abs(v-expected)<1 for v in image.info.get('dpi',(0,0)))
        helper=ROOT/'tools/figure_qa/audit_pdf_text.py'
        if helper.exists():
            check=subprocess.run([sys.executable,'-B',str(helper),str(p),'--min-pt','5','--json'],capture_output=True,text=True,encoding='utf-8')
            results[-1]['nature_skill_text_check_exit']=check.returncode
    source=Path(source) if source is not None else ROOT/'src/paper1/figures.py';helper=ROOT/'tools/figure_qa/validate_figure.py'
    if helper.exists():
        check=subprocess.run([sys.executable,'-B',str(helper),str(source),'--backend','python','--json'],capture_output=True,text=True,encoding='utf-8')
        write_json(figdir/'SOURCE_PREFLIGHT.json',{'exit_code':check.returncode,'report':json.loads(check.stdout) if check.stdout.strip().startswith('{') else check.stdout})
        source_ok=check.returncode==0
    passed=source_ok and bool(results) and all(r['font_floor_pass'] and r.get('editable_svg',True) and r.get('png_dpi_pass',True) and r.get('tiff_dpi_pass',True) and r.get('nature_skill_text_check_exit',0)==0 for r in results)
    report={'automated_pass':passed,'figures':results,'visual_inspection_status':'required_at_final_physical_size','statistical_validation_claim':False}
    write_json(figdir/'EXPORT_QA.json',report)
    if not passed:raise RuntimeError('Figure export/text audit failed')
    return report
