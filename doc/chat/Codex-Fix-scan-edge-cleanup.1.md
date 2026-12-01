# Fix scan edge cleanup

> fix the edge cleanup in the python script 055-merge-scans.py
>
> example: page 13
> input: 040-scan-pages.20261130T160520Z+0100/013.tiff
> output: 055-merge-scans/013.tiff
>
> at the right page edge:
> the script succeeds to remove some shadows around the page edge, for example between y=4135 and y=4314, or between y=3957 and y=3985, or between y=4002 and y=4050, etc...
> but the script fails to remove shadows between y=4314 and y=4488, or between y=4127 and y=4135, or between y=4107 and y=4125, etc...
>
> the script suceeds in some cases, so maybe this is just an issue with the tuning parameters

<details><summary>4 previous messages</summary>

> I’ll trace the right-edge cleanup on page 13 and check whether tuning can remove the remaining shadows without cutting into the page content.
>
> <details><summary>Explored a file, 2 lists, ran 10 commands</summary>
>
> - Ran `git status --short; rg --files --hidden -g 'AGENTS.md' -g '*merge-scans*'; ls -ld 040* 055*`
>
> - Ran `rg -n 'edge|argparse|def main' 055-merge-scans.py
> ls -l 040-scan-pages.*/013.tiff 055-merge-scans/013.tiff
> head -70 055-merge-scans.py
> for p in ./AGENTS.md ../AGENTS.md; do if test -f "$p"; then cat "$p"; fi; done`
>
> - Ran `sed -n '70,220p;710,1010p' 055-merge-scans.py
> rg -n 'def .*edge|def .*mask' 0*border*`
>
> - Ran `sed -n '590,710p' 055-merge-scans.py; sed -n '560,685p;1650,1802p' 065-remove-page-borders.py; python -c 'import cv2; print(cv2.__version__)'; cat 040-scan-pages.*/config.json`
>
> - Ran `ls -a | rg 'venv|nix|requirements'; command -v nix; ls /tmp | head -80; /usr/bin/python3 -c 'import cv2' ; sed -n '2059,2215p' 065-remove-page-borders.py; rg -n 'def scan_coordinates|valid = ' 055-merge-scans.py`
>
> <details><summary>Explored a file, 2 lists</summary>
>
> - Listed files in `hocr-065-python`
> - Read `./065-remove-page-borders.py`
> - Listed files in `013`
>
> </details>
>
> - Ran `cat /tmp/hocr-065-python /tmp/hocr-score-env; rg -n '^GRAY_GRADIENT|^SCAN_TOP' 065-remove-page-borders.py; sed -n '388,430p' 055-merge-scans.py; ls -l 000-config.py; rg -n 'do_crop|crop_odd|threshold' 000-config.py | head -30`
>
> - Ran `bash /tmp/hocr-065-python 055-merge-scans.py 040-scan-pages.20261130T160520Z+0100 --pages 13 --dst /tmp/hocr-edge-before --debug`
>
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import cv2,numpy as np
> im=cv2.imread('055-merge-scans/013.tiff',-1)
> print(im.shape,im.dtype)
> for y in [3957,3970,4010,4110,4115,4127,4130,4135,4200,4313,4314,4320,4340,4400,4450,4487]:
>  print(y, im[y,-40:].tolist())
> PY`
>
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import cv2,numpy as np,json
> d='/tmp/hocr-edge-before/debug/013/'
> s=json.load(open(d+'registration.json')); print(s['sources'])
> im=cv2.imread('040-scan-pages.20261130T160520Z+0100/013.tiff',-1)
> im=np.rot90(im)
> v=cv2.imread(d+'00-valid.png',0)
> h,w=v.shape
> m=cv2.getPerspectiveTransform(np.float32(s['sources'][0]['corners']),np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]))
> r=cv2.warpPerspective(im,m,(w,h))
> print(im.shape,v.shape)
> for y in [3957,3970,4010,4110,4115,4127,4130,4135,4200,4313,4314,4320,4340,4400,4450,4483,4487]:
>  q=round(y*(h-1)/4487)
>  print(y,q,r[q,-15:].tolist(),v[q,-15:].tolist())
> PY`
>
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import importlib, cv2,numpy as np,json
> m=importlib.import_module('055-merge-scans'); b=importlib.import_module('065-remove-page-borders'); im=np.rot90(cv2.imread('040-scan-pages.20261130T160520Z+0100/013.tiff',-1))[:,:2586].copy()
> s=json.load(open('/tmp/hocr-edge-before/debug/013/registration.json')); print(s['sources'][0]['corners'])
> for y in [3900,4000,4107,4115,4127,4135,4200,4314,4350,4400,4450,4483,4487]:
>  q=round(114+(4599-114)*y/4487); x=round(2581+(2563.5-2581)*y/4487)
>  print(y,q,x,im[q,x-10:x+11].tolist())
> PY`
>
> </details>
>
> I reproduced the gaps on page 13. In those rows, the fitted edge leaves a thin strip of scanner backing inside the page mask, and the reduced preview cannot resolve it reliably. I’m adding a bounded check at the scan’s original resolution.
>
> <details><summary>Edited a file, ran 4 commands</summary>
>
> - Wrote `./055-merge-scans.py` (+50 -6)
> - Ran `bash /tmp/hocr-065-python 055-merge-scans.py 040-scan-pages.20261130T160520Z+0100 --pages 12-14 --dst /tmp/hocr-edge-after --debug`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import cv2,numpy as np
> a,b=[cv2.imread('/tmp/hocr-edge-'+v+'/013.tiff',-1) for v in ('before','after')]
> for i,j in [(3957,3985),(4002,4050),(4107,4126),(4127,4135),(4135,4314),(4314,4488)]:
>  print(i,j, [(np.count_nonzero(z[i:j,-5:]<245),np.count_nonzero(z[i:j,-5:]<200)) for z in [a,b]])
> y,x=np.where(a!=b)
> print(len(x), 'interior',np.sum((x>=20)&(x<a.shape[1]-20)&(y>=20)&(y<a.shape[0]-20)))
> for yy in np.flatnonzero((b[4314:,-5:]<200).any(axis=1))[:50]+4314:
>  print(yy,a[yy,-6:],b[yy,-6:])
> PY
> git diff --stat`
> - Wrote `./055-merge-scans.py` (+19 -8)
> - Ran `bash /tmp/hocr-065-python 055-merge-scans.py 040-scan-pages.20261130T160520Z+0100 --pages 12-14 --dst /tmp/hocr-edge-final --debug
> git diff --check -- 055-merge-scans.py`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import cv2,numpy as np
> a,b=[cv2.imread('/tmp/hocr-edge-'+v+'/013.tiff',-1) for v in ('before','final')]
> for i,j in [(3957,3985),(4002,4050),(4107,4126),(4127,4135),(4135,4314),(4314,4488)]:
>  print(i,j, [(np.count_nonzero(z[i:j,-5:]<245),np.count_nonzero(z[i:j,-5:]<200)) for z in [a,b]])
> print('same interior',np.array_equal(a[20:-20,20:-20],b[20:-20,20:-20]))
> PY
> git diff --check -- 055-merge-scans.py`
>
> </details>
</details>

Fixed edge cleanup in [055-merge-scans.py](./055-merge-scans.py). The script now checks the transition from scanner backing to paper at full scan resolution before sampling pixels near a detected bright page edge.

Verified by rerunning pages 12–14. On page 13, the short shadow gaps cleared. In rows 4314–4487, the rightmost five columns went from 346 dark pixels below gray level 200 to zero, with 20 lighter pixels still below 245. The page interior was pixel-identical.

The regenerated [page 13](/tmp/hocr-edge-final/013.tiff) is in the verification directory. Your existing output TIFF is intact.
