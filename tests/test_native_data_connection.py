"""Native pixel reuse must preserve archive integrity and ignore annotations."""
import io
import zipfile
import pytest
from PIL import Image
from paper1.raw_sources import native_visdrone


def test_direct_dataset_pixels_and_native_ignores(tmp_path):
    raw=io.BytesIO();Image.new('RGB',(24,16),(1,2,3)).save(raw,format='JPEG');payload=raw.getvalue()
    for split,local in [('train','train'),('val','val'),('test-dev','test')]:
        image=tmp_path/'visdrone/images'/local/'0000001_00001_d_0000001.jpg'
        image.parent.mkdir(parents=True);image.write_bytes(payload)
        archive=tmp_path/'visdroneTask1ObjectDetectioninImages'/f'VisDrone2019-DET-{split}.zip'
        archive.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive,'w') as z:
            z.writestr(f'VisDrone2019-DET-{split}/images/{image.name}',payload)
            z.writestr(f'VisDrone2019-DET-{split}/annotations/{image.stem}.txt',
                '1,2,5,6,1,4,0,0\n0,0,4,4,0,0,0,0\n1,1,0,2,1,4,0,0\n')
    work=tmp_path/'forbidden_cache'
    ds=native_visdrone(tmp_path,work,read_only=True)
    assert not work.exists()
    assert len(ds['images'])==3 and len(ds['annotations'])==3
    assert all(im['ignore_regions']==[[0.,0.,4.,4.]] for im in ds['images'])
    assert len(ds['geometry_exceptions'])==3
    # A same-name re-encoded pixel file cannot silently pass as native archive data.
    image.write_bytes(payload+b'altered')
    with pytest.raises(RuntimeError,match='archive/image mismatch'):
        native_visdrone(tmp_path,work,read_only=True)
