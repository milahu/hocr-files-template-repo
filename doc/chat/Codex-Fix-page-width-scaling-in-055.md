# Fix page width scaling in 055

> fix the python script 055-merge-scans.py
>
> currently it applies a wrong horizontal scaling to the scanned book pages, so for example, on page 32, the resulting page width is about 4.64% too wide. i have measured this at the width of the text block
>
> the input image has a (unbinded!) page width of about 111.7 mm. the expected unbinded page width is `config.unbinded_page_width_mm = 113`, so in the X-direction, the image should be scaled only by `113 / 111.7 = 1.0116383169203222`. and then the script should restore the full ("binded") page width of `config.page_width_mm = 114` by adding white pixels to the inside edge of the page, on page 32 (an even page) the inside edge is the right edge
>
> example files for page 32:
> input: 040-scan-pages.20261130T160520Z+0100/032.tiff
> output: 055-merge-scans/032.tiff
> debug output: 055-merge-scans/debug/032/
>
> (i am starting to regret the merging of multiple smaller scripts into this one large 055 script, maybe in the future i will return to the previous "modular" architecture... but for now, lets try to fix the large 055 script)

<details><summary>4 previous messages</summary>

> I’ll trace how `055-merge-scans.py` sets the horizontal scale and restores the binding margin, then verify the fix on page 32.
>
> <details><summary>Explored 2 searches, 2 lists, ran 8 commands</summary>
>
> - Ran `git status --short; rg --files --hidden -g AGENTS.md -g '*055*' -g '*config*'; ls 055-merge-scans/debug/032/; rg -n 'unbind|page_width|resize|warp|scale|padding|argparse' 055-merge-scans.py`
>
> - Ran `sed -n '1,205p;710,960p' 055-merge-scans.py
> cat 055-merge-scans/debug/032/registration.json
> ls -ld 040-scan-pages* 055-merge-scans
> rg -n 'scan_resolution|unbinded_page|page_width_px' 000-config.py`
>
> - Ran `cat 040-scan-pages.20261130T160520Z+0100/config.json
> rg -n 'remove_bottom_white_rectangle|def render|input_coordinates|translation' 060-rotate-crop.py 055-merge-scans.py
> rg -n 'unbinded_page_width.*mm|page_width_px' _shared.py 0662-restore-page-size.py
> sed -n '1,120p' 000-config.py
> which python python3
> python -c 'import cv2'`
>
> - Ran `sed -n '30,100p' 060-rotate-crop.py
> sed -n '633,703p' 055-merge-scans.py
> ls -a | head -80
> rg -n 'do_crop|crop_even|keep_small' 000-config.py _shared.py
> ls -d /nix/store/*opencv* /tmp/* | head -50`
>
> - Ran `identify 040-scan-pages.20261130T160520Z+0100/032.tiff 055-merge-scans/032.tiff
> cat shell.nix
> ls /tmp | rg 'scan|venv'
> ls -a .agents
> sed -n '1090,1185p' 0662-restore-page-size.py
> rg -n '111.7|4.64' --glob '*.py' --glob '*.txt'`
>
> - Ran `ls -d /nix/store/*python3-3.13*env /nix/store/*python3-3.14*env
> ls /tmp -a | head -80
> rg -n 'def detect_edge_points|EDGE_LEFT' 065-remove-page-borders.py`
>
> - Ran `for p in /nix/store/*python3-3.1*-env/bin/python; do if "$p" -c 'import cv2,psutil,tqdm,PIL,skimage' 2>/dev/null; then echo "$p"; break; fi; done
> sed -n '560,602p' 065-remove-page-borders.py
> ls /tmp | rg '055|python'`
>
> - Ran `/nix/store/1yiw3ldk43wkwkr5r0m78w8pmb7cpz8f-python3-3.13.12-env/bin/python - <<'PY'
> import cv2,numpy as np
> x=cv2.imread('040-scan-pages.20261130T160520Z+0100/032.tiff',0)
> for i in [0,1,10,2500,2550,2580,2590,2591,2592,2600,2620,2640,2660,2680,2700,2750,2899]:
>  r=x[i,200:4500]; print(i,np.percentile(r,[0,1,10,50,90,99,100]),np.mean(x[i]<250))
> print(cv2.threshold(x,0,255,cv2.THRESH_OTSU)[0])
> PY
> rg -n 'text_block_width_mm|text_block_height_mm' 0662-restore-page-size.py
> sed -n '1,100p' /tmp/055-base-metrics.py`
>
> <details><summary>Explored 2 searches, 2 lists</summary>
>
> - Searched for `text_block_width|scan.*scale|feed.*scale|scan.*width_mm` in `_shared.py`
> - Searched for `def register|x_source|y_source` in `055-merge-scans.py`
> - Listed files in `hocr-065-python`
> - Listed files in `000-config.py`
>
> </details>
>
> </details>
>
> The script stretches the fitted edge-to-edge span to the target width. On page 32, that span is about 2,555 pixels, which explains the larger correction. I’ll add a way to use your 111.7 mm measurement and keep the binding strip outside the deskewed image.
>
> <details><summary>Edited a file, ran 3 commands</summary>
>
> - Wrote `./055-merge-scans.py` (+35 -2)
> - Wrote `./055-merge-scans.py` (+2 -1)
> - Ran `/nix/store/1yiw3ldk43wkwkr5r0m78w8pmb7cpz8f-python3-3.13.12-env/bin/python 055-merge-scans.py 040-scan-pages.20261130T160520Z+0100 --pages 31-32 --measured-unbinded-page-width-mm 111.7 --debug --dst /tmp/hocr-055-width-verification`
> - Wrote `./055-merge-scans.py` (+17 -20)
> - Ran `git diff --check
> rg -n 'def apply_level|out_h|out_w|render\(' 075-level.py 055-merge-scans.py
> /nix/store/1yiw3ldk43wkwkr5r0m78w8pmb7cpz8f-python3-3.13.12-env/bin/python 055-merge-scans.py 040-scan-pages.20261130T160520Z+0100 --pages 31-32 --measured-unbinded-page-width-mm 111.7 --debug --dst /tmp/hocr-055-width-verification`
> - Ran `/nix/store/1yiw3ldk43wkwkr5r0m78w8pmb7cpz8f-python3-3.13.12-env/bin/python - <<'PY'
> import cv2, numpy as np
> from pathlib import Path
> base=Path('/tmp/hocr-055-width-verification')
> for page in ('031','032'):
>     image=cv2.imread(str(base/f'{page}.tiff'),0)
>     picks=cv2.imread(str(base/f'debug/{page}/source-index.png'),-1)
>     margin=np.s_[:,:24] if page=='031' else np.s_[:,-24:]
>     assert image.shape == (4488, 2693)
>     assert np.all(image[margin]==255) and np.all(picks[margin]==0)
>     print(page, image.shape, '24 white binding pixels')
> sift=cv2.SIFT_create(nfeatures=3000)
> a=cv2.rotate(cv2.imread('040-scan-pages.20261130T160520Z+0100/032.tiff',0),cv2.ROTATE_90_CLOCKWISE)
> for path in ('055-merge-scans/032.tiff',str(base/'032.tiff')):
>     b=cv2.imread(path,0)
>     ak,ad=sift.detectAndCompute(cv2.resize(a,None,fx=.5,fy=.5),None)
>     bk,bd=sift.detectAndCompute(cv2.resize(b,None,fx=.5,fy=.5),None)
>     matches=[m for m,n in cv2.BFMatcher().knnMatch(ad,bd,k=2) if m.distance < .72*n.distance]
>     affine,mask=cv2.estimateAffine2D(np.float32([ak[m.queryIdx].pt for m in matches]),np.float32([bk[m.trainIdx].pt for m in matches]))
>     print(path, affine[0,0], mask.sum())
> PY
> git diff --check`
>
> </details>
</details>

Fixed [055-merge-scans.py](./055-merge-scans.py) to accept a measured unbound width via `--measured-unbinded-page-width-mm`. With `111.7`, it applies the configured `113 / 111.7` horizontal correction and adds a white binding strip after deskewing to reach 114 mm.

Verified on pages 31 and 32. Matching text features on page 32 measured about **1.15% horizontal enlargement**, down from **4.41%** in the old output. Both pages are 2693 × 4488 pixels at 600 dpi, with a 24-pixel white binding strip on the left for page 31 and on the right for page 32.

The verification files are in `/tmp/hocr-055-width-verification`. To apply the measurement on future runs, pass `--measured-unbinded-page-width-mm 111.7` or set `measured_unbinded_page_width_mm = 111.7` in the book config.

> > Fixed [055-merge-scans.py](./055-merge-scans.py) to accept a measured unbound width via `--measured-unbinded-page-width-mm`. With `111.7`
>
> no, that new CLI argument makes no sense. this width is a project-wide constant defined in 000-config.py, which is read by the `_shared.load_config` function to `config.unbinded_page_width_mm`.
>
> remove the CLI argument, and use the constant `config.unbinded_page_width_mm`
>
> also, the X-scaling is still wrong!
>
> again, on page 32:
>
> the current output image has a wrong width of 2693 pixels = 114.9 mm (at 600 dpi)
>
> but it should be 114 mm = 2671.875 pixels, because `config.page_width_mm = 114`
>
> also, the width of the text block is too wide (102 versus 99 mm), which indicates that the script failed to restore the unbinded page width (`config.unbinded_page_width_mm = `113).
>
> the script should stretch the unbinded page width from about 109 mm to 113 mm, and later the script should add white pixels (with a width of 1 mm) to the inside edge to restore the full page width of 114 mm.
>
> try to fix the 055 script. this has already been working in the 065 script.
>
> Response annotation
>
> > Fixed 055-merge-scans.py to accept a measured unbound width via --measured-unbinded-page-width-mm. With 111.7

<details><summary>2 previous messages</summary>

> I’ll remove the CLI override and compare the width and DPI calculations in `055` with the ones in `065`, then rerun page 32 with the project config.
>
> <details><summary>Edited a file, explored 3 files, 5 searches, 2 lists, ran 6 commands</summary>
>
> - Ran `sed -n '220,255p' _shared.py
> sed -n '2300,2490p' 065-remove-page-borders.py
> rg -n 'page_width_px|page_height_px|get_rotated_x_y|text_block_width' _shared.py 065-remove-page-borders.py
> rg -n 'measured|target =|size =' 055-merge-scans.py
> git diff --stat`
>
> - Ran `rg -n 'warp|resize|scale|25\.4|25\.6|output_size' 065-remove-page-borders.py | tail -75
> sed -n '2490,2720p' 065-remove-page-borders.py
> ls -ld 065-remove-page-borders* 0662-restore-page-size*; identify -verbose 055-merge-scans/032.tiff | rg 'Resolution|Units'`
>
> - Ran `sed -n '2920,3200p' 065-remove-page-borders.py | rg -n -C 3 'expected_w|inside_top|homography|rotation|width|transform'
> sed -n '3370,3600p' 065-remove-page-borders.py | rg -n -C 4 'expected_w|inside_top|width|transform'
> rg -n 'use_three_edge|page_width_mm|text_block' 000-config.py
> identify -format '%x %y %U\n' 040-scan-pages.20261130T160520Z+0100/032.tiff 055-merge-scans/032.tiff`
>
> <details><summary>Explored 3 files, 5 searches, 2 lists</summary>
>
> - Read `./075-level.py`
> - Searched for `DPI|XDPI|TIFF_RESUNIT`
> - Read `./0662-restore-page-size.py`
> - Searched for `text_block|text block|body` in `055-merge-scans.py`
> - Searched for `debug|def .*deskew` in `065-remove-page-borders.py`
> - Listed files in `tmp`
> - Searched for `065|width`
> - Listed files in `hocr-065-check`
> - Searched for `text_block_width_mm|text_block_height_mm`
> - Read `./_shared.py`
>
> </details>
>
> - Ran `rg -n -A 32 'def scan_coordinates' 055-merge-scans.py
> sed -n '35,70p' _shared.py
> sed -n '258,282p' _shared.py
> rg -n 'SCAN.*(DPI|RESOLUTION)|TIFF_XDPI' /nix/store/*opencv*/include/opencv4/opencv2/imgcodecs.hpp | head`
>
> - Wrote `./055-merge-scans.py` (+20 -19)
>
> - Ran `git diff --check
> /nix/store/1yiw3ldk43wkwkr5r0m78w8pmb7cpz8f-python3-3.13.12-env/bin/python 055-merge-scans.py 040-scan-pages.20261130T160520Z+0100 --pages 31-32 --debug --dst /tmp/hocr-055-width-config`
>
> - Ran `identify -format '%f %wx%h %x %y %U\n' /tmp/hocr-055-width-config/0*.tiff
> /nix/store/1yiw3ldk43wkwkr5r0m78w8pmb7cpz8f-python3-3.13.12-env/bin/python - <<'PY'
> import cv2,numpy as np
> from pathlib import Path
> base=Path('/tmp/hocr-055-width-config')
> for page, strip in [('031',np.s_[:,:24]),('032',np.s_[:,-24:])]:
>  im=cv2.imread(str(base/f'{page}.tiff'),0)
>  mask=cv2.imread(str(base/f'debug/{page}/source-index.png'),-1)
>  assert im.shape==(4488,2693) and np.all(im[strip]==255) and np.all(mask[strip]==0)
> sift=cv2.SIFT_create(nfeatures=3000)
> items=[]
> for p in ['055-merge-scans/032.tiff',str(base/'032.tiff')]:
>  im=cv2.imread(p,0)
>  items.append(sift.detectAndCompute(cv2.resize(im,None,fx=.5,fy=.5),None))
> (ak,ad),(bk,bd)=items
> matches=[m for m,n in cv2.BFMatcher().knnMatch(ad,bd,k=2) if m.distance < .72*n.distance]
> affine, mask = cv2.estimateAffine2D(np.float32([ak[m.queryIdx].pt for m in matches]),np.float32([bk[m.trainIdx].pt for m in matches]))
> print(f'{mask.sum()} matched features, old to new X factor {affine[0,0]:.5f}, 102 mm becomes {102*affine[0,0]:.2f} mm')
> PY
> git diff --check`
>
> </details>
</details>

Removed the CLI override. `055-merge-scans.py` now uses `config.unbinded_page_width_mm` for the 113 mm target and accounts for the scanner’s white trailing rows when calculating horizontal scale. It then adds the 1 mm white binding strip after deskewing. :codex-annotation{index="1" id="8106fd1e-3d8d-4a68-9894-a523c6a37ef1"}

I reran pages 31 and 32. Matching 988 text features on page 32 showed a 2.92% reduction in horizontal scale, which puts your 102 mm measurement at **99.02 mm**. The 24-pixel binding strip is on the right for page 32 and on the left for page 31.

At 600 dpi, 114 mm is `114 × 600 / 25.4 = 2692.91` pixels, which rounds to **2693 pixels**. The old TIFF was tagged at 72 dpi. The new TIFF is tagged at 600 dpi. You can inspect the regenerated [page 32](/tmp/hocr-055-width-config/032.tiff).

> ok, now the X-scaling seems correct (now the text block has the expected width of 99 mm), but now still the output image has too much width (115 versus 114 mm), almost as if it would use (the wrong) `config.book_width_mm = 115` instead of (the correct) `config.page_width_mm = 114` to add white pixels to the inside edge

<details><summary>2 previous messages</summary>

> I’ll check the current page 32 TIFF’s pixel dimensions and resolution tags, then trace which config value determines the binding padding.
>
> <details><summary>Ran 2 commands</summary>
>
> - Ran `ls -l 055-merge-scans/032.tiff /tmp/hocr-055-width-config/032.tiff
> identify -format '%i %wx%h %x %y %U\n' 055-merge-scans/032.tiff /tmp/hocr-055-width-config/032.tiff
> rg -n 'book_width_mm|page_width_px|page_width_mm|padding =|TIFF_' 055-merge-scans.py _shared.py 000-config.py
> ls -ld 055-merge-scans
> git diff --check`
> - Ran `/nix/store/1yiw3ldk43wkwkr5r0m78w8pmb7cpz8f-python3-3.13.12-env/bin/python - <<'PY'
> from PIL import Image
> from _shared import load_config
> c=load_config()
> with Image.open('055-merge-scans/032.tiff') as im:
>     print('config', c.page_width_mm, c.book_width_mm, c.unbinded_page_width_mm, c.scan_resolution)
>     print('TIFF', im.size, {tag: im.tag_v2.get(tag) for tag in (282,283,296)})
>     print('width in mm', im.width*25.4/float(im.tag_v2[282]))
>     print('right binding strip range', im.crop((2669,0,2693,im.height)).getextrema())
>     print('115 mm would be', round(c.book_width_mm*c.scan_resolution/25.4), 'px')
> PY`
>
> </details>
</details>

I checked `055-merge-scans/032.tiff` directly. It is **2693 pixels wide at 600 dpi**, which is **114.004 mm** after rounding to a whole pixel. The script uses `config.page_width_mm = 114` and adds 24 white pixels on the right. A 115 mm page at 600 dpi would be 2717 pixels wide.

I left the script unchanged. Where are you seeing 115 mm? If it’s in a viewer, PDF, or print dialog, I can trace the measurement there.

> ah, my bad.
> i was using the wrong pixel-to-mm factor `600 / 25.6`, but the correct pixel-to-mm factor is `600 / 25.4`

That explains the discrepancy. At 600 dpi, multiply pixels by `25.4 / 600` to get millimeters. Page 32’s 2693 pixels come to **114.004 mm**.

> this is still broken
> (or again broken since commit cf30de3030fe17a1eed75a48a8baebb5778f8e9f)
>
> example: page 9
> input: 040-scan-pages.20261130T160520Z+0100/009.tiff
> output: 055-merge-scans/009.tiff
>
> the output page width is correct (114 mm)
> but the text block width is only about 96.7 mm but it should be 99 mm
> and the shadow around the unbinded inside edge is 4 mm away from the full ("binded") inside edge, but that difference should only be 2 mm.
> this means that the 055 script failed to restore the unbinded page width of 113 mm, in this case it restored a width of about 111 mm

<details><summary>2 previous messages</summary>

> I’ll compare pages 9 and 32 to see why the scan-width correction shrinks page 9’s text and leaves extra space at the binding edge.
>
> <details><summary>Edited a file, ran 8 commands</summary>
>
> - Ran `git log -5 --oneline
> git show --stat cf30de3030fe17a1eed75a48a8baebb5778f8e9f
> sed -n '119,199p' 055-merge-scans.py
> ls 055-merge-scans/debug/{009,032}
> git status --short 055-merge-scans.py
> identify -format '%f %wx%h\n' 040-scan-pages.20261130T160520Z+0100/{009,032}.tiff 055-merge-scans/{009,032}.tiff`
> - Ran `sed -n '199,267p' 055-merge-scans.py
> cat 055-merge-scans/debug/009/registration.json
> git show cf30de3 -- 055-merge-scans.py
> ls /tmp | rg '055|edge'`
> - Ran `/nix/store/1yiw3ldk43wkwkr5r0m78w8pmb7cpz8f-python3-3.13.12-env/bin/python - <<'PY'
> import importlib as i,cv2,numpy as np
> m=i.import_module('055-merge-scans'); r=i.import_module('060-rotate-crop')
> for p in (9,32):
>  a=cv2.imread(f'040-scan-pages.20261130T160520Z+0100/{p:03}.tiff',0); t=r.remove_bottom_white_rectangle(a); print(p,a.shape,t.shape,len(a)-len(t)-6000/25.4)
>  for j in [0,5,20,30,40,50,60,70,100,2500,2530,2550,2570,2590,2610,2630,2650]:
>   print(j,round(np.median(a[j,200:4500])),end='; ')
>  print()
> PY
> ls /tmp/hocr-edge-before /tmp/hocr-edge-final`
> - Ran `rg -n 'text_block|def content_angle' 055-merge-scans.py 000-config.py
> which tesseract
> for p in 055-merge-scans/009.tiff /tmp/hocr-055-width-config/032.tiff; do tesseract "$p" stdout --psm 6 tsv 2>/dev/null | awk -F '\t' '$1==4 {print $7,$8,$9,$10}'; done`
> - Ran `/nix/store/1yiw3ldk43wkwkr5r0m78w8pmb7cpz8f-python3-3.13.12-env/bin/python - <<'PY'
> import cv2,numpy as np
> for p in [7,8,9,10,11,12,13,14,30,31,32,33,34]:
>  a=cv2.imread(f'040-scan-pages.20261130T160520Z+0100/{p:03}.tiff',0)[:150,472:4252]
>  a=np.percentile(a,75,axis=1)
>  print(p,*[round(np.median(a[l:r]),1) for l,r in [(0,3),(3,12),(12,40),(40,75),(75,125)]])
> PY`
> - Wrote `./055-merge-scans.py` (+19 -0)
> - Ran `git diff --check
> /nix/store/1yiw3ldk43wkwkr5r0m78w8pmb7cpz8f-python3-3.13.12-env/bin/python 055-merge-scans.py 040-scan-pages.20261130T160520Z+0100 --pages 9,32 --debug --dst /tmp/hocr-055-binding-shadow`
> - Ran `/nix/store/1yiw3ldk43wkwkr5r0m78w8pmb7cpz8f-python3-3.13.12-env/bin/python - <<'PY'
> import cv2,numpy as np
> from pathlib import Path
> out=Path('/tmp/hocr-055-binding-shadow')
> sift=cv2.SIFT_create(nfeatures=3500)
> def features(im):
>  return sift.detectAndCompute(cv2.resize(im,None,fx=.5,fy=.5),None)
> for p, old in [(9,'055-merge-scans/009.tiff'),(32,'/tmp/hocr-055-width-config/032.tiff')]:
>  page=f'{p:03}'
>  a=cv2.imread(old,0); b=cv2.imread(str(out/f'{page}.tiff'),0)
>  ak,ad=features(a); bk,bd=features(b)
>  pairs=[m for m,n in cv2.BFMatcher().knnMatch(ad,bd,k=2) if m.distance < .72*n.distance]
>  affine, matched=cv2.estimateAffine2D(np.float32([ak[m.queryIdx].pt for m in pairs]),np.float32([bk[m.trainIdx].pt for m in pairs]))
>  print(page,'horizontal scale',affine[0,0], 'feature count', matched.sum())
>  assert b.shape==(4488,2693)
>  assert np.all((b[:,:24] if p%2 else b[:,-24:])==255)
>  if p==9:
>   print('estimated text width',96.7*affine[0,0])
>   for im in [a,b]:
>    profile=np.percentile(im[500:4000,:150],75,axis=0)
>    print('near binding',[(x,round(np.median(profile[x:x+8]),1)) for x in range(24,128,8)])
> PY
> identify -format '%f %wx%h %x %U\n' /tmp/hocr-055-binding-shadow/{009,032}.tiff
> git diff --check`
> - Ran `/nix/store/1yiw3ldk43wkwkr5r0m78w8pmb7cpz8f-python3-3.13.12-env/bin/python - <<'PY'
> import cv2,numpy as np
> for root in ('055-merge-scans','/tmp/hocr-055-binding-shadow'):
>  for name in ('deskewed-unleveled','source-index'):
>   a=cv2.imread(f'{root}/debug/009/{name}.png',-1)[500:4000,:150]
>   if name=='source-index':
>    print(root, np.flatnonzero((a>0).mean(axis=0)>.5)[0])
>   else:
>    v=np.median(a,axis=0); print(np.argmin(v),v.min(),[(x,round(v[x:x+8].mean(),1)) for x in range(24,125,8)])
> PY`
>
> </details>
</details>

Fixed `055-merge-scans.py` so a visible binding shadow prevents the scanner’s trailing white rows from being counted as missing page width. On page 9, that correction had inserted 70 extra white pixels at the binding edge and compressed the text.

I regenerated pages 9 and 32. Matched text features put page 9’s text block at **about 99.3 mm**, up from your 96.7 mm measurement. The scanned paper now starts immediately after the 1 mm white binding strip. Page 32’s text scale is unchanged, and both pages remain 114 mm wide at 600 dpi.

[Regenerated page 9](/tmp/hocr-055-binding-shadow/009.tiff) · [Regenerated page 32](/tmp/hocr-055-binding-shadow/032.tiff)
