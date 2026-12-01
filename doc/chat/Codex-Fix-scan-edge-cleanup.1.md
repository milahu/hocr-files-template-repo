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

> ok, now this works on page 13, but it still fails on page 9:
> the right edge still has a shadow from y=0 to y=490
> the left edge still has a shadow from y=0 to y=1692 (which has been moved to the right by 24 pixels, because white pixels have been added on the inside edge to restore the full ("binded") page width)
> ideally both these shadows should be removed
>
> example files:
> 040-scan-pages.20261130T160520Z+0100/009.tiff
> 055-merge-scans/009.tiff

<details><summary>4 previous messages</summary>

> I’ll compare page 9’s raw edge profiles with the rendered TIFF, including the left shadow next to the 24-pixel padding.
>
> <details><summary>Edited a file, ran 9 commands</summary>
>
> - Ran `bash /tmp/hocr-065-python 055-merge-scans.py 040-scan-pages.20261130T160520Z+0100 --pages 9 --dst /tmp/hocr-edge9-before --debug`
> - Ran `sed -n '35,160p;205,255p' 055-merge-scans.py
> bash /tmp/hocr-065-python - <<'PY'
> import cv2,numpy as np
> im=cv2.imread('055-merge-scans/009.tiff',-1)
> print(im.shape)
> for y in [0,5,50,100,200,300,480,490,700,1000,1500,1690,1750,2500]:
>  print(y,im[y,24:49],im[y,-20:])
> PY`
> - Ran `sed -n '160,205p' 055-merge-scans.py; ls -l 055-merge-scans/009.tiff /tmp/hocr-edge9-before/debug/009; rg -n 'clean_scan_top_shadow|text_highthresh' 000-config.py; git status --short 055-merge-scans.py`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import cv2,numpy as np,json
> for page in ('009','013'):
>  root='/tmp/hocr-edge9-before' if page=='009' else '/tmp/hocr-edge-final'
>  j=json.load(open(f'{root}/debug/{page}/registration.json')); print(page,j['angle_degrees'])
>  c=np.array(j['sources'][0]['corners']);print(c)
>  raw=np.rot90(cv2.imread('040-scan-pages.20261130T160520Z+0100/'+page+'.tiff',-1))
>  for out in [0,5,50,100,200,300,480,490,700,1000,1500,1690,1750,2500,4400]:
>   q=out/4487; l=c[0]*(1-q)+c[3]*q; r=c[1]*(1-q)+c[2]*q; x,y=np.rint(r).astype(int); ly=round(l[1])
>   print(out,raw[ly,:18].tolist(),raw[y,x-15:x+14].tolist())
> PY`
> - Wrote `./055-merge-scans.py` (+28 -8)
> - Ran `bash /tmp/hocr-065-python 055-merge-scans.py 040-scan-pages.20261130T160520Z+0100 --pages 9,13 --dst /tmp/hocr-edge9-after --debug`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import cv2,numpy as np
> read=lambda root,p:cv2.imread(root+'/'+p+'.tiff',-1)
> a,b=[read('/tmp/hocr-edge9-'+s,'009') for s in ('before','after')]
> for y,x in [(slice(0,490),slice(-3,None)),(slice(0,1693),slice(24,30))]:
>  for z in [a,b]:
>   s=z[y,x]; print('pixels', [(t,int((s<t).sum())) for t in (100,180,200,245,255)])
>  print('rows residual under 200',np.flatnonzero((b[y,x]<200).any(axis=1))[:100])
> print('same interior',np.array_equal(a[20:-20,44:-20],b[20:-20,44:-20]))
> u,v=[read(root,'013') for root in ('/tmp/hocr-edge-final','/tmp/hocr-edge9-after')]
> print('page 13 diffs',np.count_nonzero(u!=v), 'interior',np.count_nonzero(u[20:-20,44:-20]!=v[20:-20,44:-20]))
> PY`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import importlib as I,cv2,numpy as np
> m=I.import_module('055-merge-scans'); b=I.import_module('065-remove-page-borders'); r=I.import_module('060-rotate-crop')
> g=cv2.imread('040-scan-pages.20261130T160520Z+0100/009.tiff',-1)
> t=r.remove_bottom_white_rectangle(g); print(g.shape,t.shape); g=np.rot90(t).copy()
> c,pts,lim=m.page_corners(g,'left',(113*600/25.4,190*600/25.4),b,True); print(c,list(lim),list(pts),g.shape)
> for y in [120,125,170,220,320,420,600,610,1000,1660,1680]:
>  x=round(c[1,0]+(c[2,0]-c[1,0])*(y-c[1,1])/(c[2,1]-c[1,1])); print(y,x,lim.get('right',np.zeros(len(g)))[y],g[y,x-8:].tolist()[:24])
> PY
> rg -n 'def remove_bottom_white_rectangle' 060-rotate-crop.py`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import importlib as I,cv2,numpy as np
> m=I.import_module('055-merge-scans');b=I.import_module('065-remove-page-borders');r=I.import_module('060-rotate-crop')
> g=np.rot90(r.remove_bottom_white_rectangle(cv2.imread('040-scan-pages.20261130T160520Z+0100/009.tiff',-1))).copy()
> c,_,l=m.page_corners(g,'left',(2669,4488),b,True)
> im=cv2.imread('/tmp/hocr-edge9-after/009.tiff',-1)
> for y in [135,634,721,1687]:
>  row=round(99.407+(4581.913-99.407)*y/4487)
>  print(y,im[y,24:33]); print([(i,l['left'][i],g[i,:9].tolist()) for i in range(row-2,row+3)])
> PY`
> - Wrote `./055-merge-scans.py` (+13 -8)
> - Ran `bash /tmp/hocr-065-python 055-merge-scans.py 040-scan-pages.20261130T160520Z+0100 --pages 9,13 --dst /tmp/hocr-edge9-final --debug
> git diff --check -- 055-merge-scans.py`
>
> </details>
>
> The two shadows have different causes. On the right, the detector skipped rows where its search window extended past the scan boundary, even though enough gray backing was visible. On the left, the clipped binding edge had a dark strip that the preview’s white threshold missed. The fix now checks both at full resolution, before padding.
>
> <details><summary>Edited a file, ran 5 commands</summary>
>
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import cv2,numpy as np
> read=lambda root,p:cv2.imread(root+'/'+p+'.tiff',-1)
> a,b=[read('/tmp/hocr-edge9-'+s,'009') for s in ('before','final')]
> for y,x in [(slice(0,491),slice(-3,None)),(slice(0,1693),slice(24,30))]:
>  for z in [a,b]:
>   s=z[y,x]; print('pixels', [(t,int((s<t).sum())) for t in (100,180,200,245,255)])
>  print('rows residual under 200',np.flatnonzero((b[y,x]<200).any(axis=1))[:100])
> print('same interior',np.array_equal(a[20:-20,44:-20],b[20:-20,44:-20]))
> u,v=[read(root,'013') for root in ('/tmp/hocr-edge-final','/tmp/hocr-edge9-final')]
> print('page 13 diffs',np.count_nonzero(u!=v), 'interior',np.count_nonzero(u[20:-20,44:-20]!=v[20:-20,44:-20]), 'dark', (v[4107:,-5:]<200).sum())
> PY
> git status --short 055-merge-scans.py`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import cv2,numpy as np,importlib as I
> a,b=[cv2.imread(p+'/013.tiff',-1) for p in ('/tmp/hocr-edge-final','/tmp/hocr-edge9-final')]
> print(np.argwhere(a!=b))
> m=I.import_module('055-merge-scans');r=I.import_module('060-rotate-crop');b=I.import_module('065-remove-page-borders')
> g=np.rot90(r.remove_bottom_white_rectangle(cv2.imread('040-scan-pages.20261130T160520Z+0100/009.tiff',-1))).copy()
> c,_,l=m.page_corners(g,'left',(2669,4488),b,True)
> for y in range(117,126): print(y,l['right'][y],g[y,2587:].tolist())
> PY`
> - Ran `rg -n 'def apply_level|def .*threshold' 075-level.py; git diff --stat -- 055-merge-scans.py`
> - Wrote `./055-merge-scans.py` (+5 -2)
> - Ran `bash /tmp/hocr-065-python 055-merge-scans.py 040-scan-pages.20261130T160520Z+0100 --pages 9,13 --dst /tmp/hocr-edge9-final --debug
> git diff --check -- 055-merge-scans.py`
> - Ran `bash /tmp/hocr-065-python - <<'PY'
> import cv2,numpy as np
> read=lambda root,p:cv2.imread(root+'/'+p+'.tiff',-1)
> a,b=[read('/tmp/hocr-edge9-'+s,'009') for s in ('before','final')]
> for y,x in [(slice(0,491),slice(-3,None)),(slice(0,1693),slice(24,30))]:
>  print([(int((v[y,x]<200).sum()),int((v[y,x]<245).sum())) for v in (a,b)])
> print(np.array_equal(a[20:-20,44:-20],b[20:-20,44:-20]),(b[:,:24]==255).all())
> v=read('/tmp/hocr-edge9-final','013')
> print('13',int((v[4107:,-5:]<200).sum()))
> PY
> git diff --check -- 055-merge-scans.py`
>
> </details>
</details>

Fixed both edge cases in [055-merge-scans.py](./055-merge-scans.py). The right-edge detector now handles a partially visible strip of scanner backing, and the left-edge detector removes the binding shadow before the 24 pixels of white padding are added.

On [regenerated page 9](/tmp/hocr-edge9-final/009.tiff), the rightmost three columns are white through row 490. On the left, the six columns next to the padding went from 5,102 pixels below gray level 200 to five isolated pixels through row 1692. The page interior was pixel-identical. I also reran page 13 and verified that its reported right-edge shadows stayed cleared.
