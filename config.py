# TODO set config values

num_pages = 0

# the cover pages are appended after the content pages
# to preserve the page numbers of content pages
front_cover_page = num_pages + 1
back_cover_page = num_pages + 2

# spine and back cover are joined into one page
spine_cover_page = back_cover_page
spine_width_px = 0

# extra cover pages: dust jacket flaps
front_flap_page = 0
back_flap_page = 0
# front_flap_page = num_pages + 3
# back_flap_page = num_pages + 4

extra_cover_pages = []

color_pages = []

# pages with images (grayscale or color)
# TODO use the OCR result to separate text and image regions
# default: infer image_pages from color_pages
# image_pages = []

# scanner limits
max_scan_width_mm = 215.88
max_scan_height_mm = 355.567

# physical page size (before unbinding)
page_width_mm = 0
page_height_mm = 0
pages_block_depth_mm = 0

# physical book size
book_width_mm = page_width_mm + 0.5 # add 0.5 mm for the softcover glue binding
book_height_mm = page_height_mm
book_depth_mm = pages_block_depth_mm + 0.6 # add 0.6 mm for the softcover front and back

# physical page width after unbinding
# unbinding removes a small strip (about 5 mm width) from the inside edge
unbinded_page_width_mm = page_width_mm - 5 # 5 mm width was removed

# TODO use 4 unbinded widths:
# 1. top width of the first page
# 2. top width of the last page
# 3. bottom width of the first page
# 4. bottom width of the last page
# for simplicity, we can assume linear gradients between these widths
unbinded_page_width_front_top_mm = unbinded_page_width_mm + 0
unbinded_page_width_front_bottom_mm = unbinded_page_width_mm + 0
unbinded_page_width_back_top_mm = unbinded_page_width_mm + 0
unbinded_page_width_back_bottom_mm = unbinded_page_width_mm + 0

# physical size of the text block
# this is useful to restore the physical aspect ratio in 0662-restore-page-size.py
# NOTE the bottom of the text block is the baseline of the last line
# (not the descender line of the last line)
# NOTE the top of the text block is the ascender line of the first line
# (not the mean line of the first line)
# TODO should the text block height include
# the height of running headers or running footers
# like page numbers or chapter titles?
text_block_width_mm = 0
text_block_height_mm = 0

# which physical page edge is fed first into the document scanner?
# that edge becomes the scan top edge
# possible value: "inside" or "top" or "bottom"
# the value "outside" makes no sense
# because the scanner removes a small part of the scan top edge
# so that edge can no longer be used to detect the page rotation
# so if possible, the user should try to feed the physical inside edge first into the scanner
# Rotation and scanner-area dimensions are derived in _shared.load_config().
# scan_top_edge = "inside"
# scan_top_edge = "top"
# scan_top_edge = "bottom"
scan_top_edge = "inside"

# Less clearance than this makes the outside edge unreliable for detection.
outside_edge_detection_min_margin_mm = 2.0

# add margin for 065-remove-page-borders.py
scan_margin = 10

# no! do this only in 040-scan-pages.py
# scan_x = scan_x + scan_margin
# scan_y = scan_y + scan_margin



# 300 dpi -> 12 MB
# 600 dpi -> 50 MB
# 1200 dpi -> 200 MB
# scan_resolution = 300
scan_resolution = 600
# scan_resolution = 1200

# uncompressed image format
# no. JPEG quality is too low (below 95%) and not configurable
# scan_format = "jpg"
# no. PNG compression is too slow
# scan_format = "png"
# PNM and TIFF formats are uncompressed = fast
# scan_format = "pnm"
scan_format = "tiff"

import cv2

cv2_imwrite_params = [
    # disable compression in TIFF container (lossless)
    # done 480 pages in 150 seconds using 6 workers
    # 24825889728     060-rotate-crop # 100%
    # cv2.IMWRITE_TIFF_COMPRESSION, cv2.IMWRITE_TIFF_COMPRESSION_NONE,

    # default: use LZW compression in TIFF container (lossless)
    # done 480 pages in 111 seconds using 6 workers
    # done 480 pages in 140 seconds using 6 workers
    # 6948263236      060-rotate-crop # 28%
    # cv2.IMWRITE_TIFF_COMPRESSION, cv2.IMWRITE_TIFF_COMPRESSION_LZW,

    # default: use Deflate compression in TIFF container (lossless)
    # done 480 pages in 120 seconds using 6 workers
    # 5928015210      060-rotate-crop # 24%
    cv2.IMWRITE_TIFF_COMPRESSION, cv2.IMWRITE_TIFF_COMPRESSION_ADOBE_DEFLATE,

    # default: use ZSTD compression in TIFF container (lossless)
    # done 480 pages in 130 seconds using 6 workers
    # 5985643952      060-rotate-crop # 24%
    # cv2.IMWRITE_TIFF_COMPRESSION, cv2.IMWRITE_TIFF_COMPRESSION_ZSTD,
]

pil_image_save_kwargs = dict(
    format="TIFF",
    compression="tiff_adobe_deflate",
)



# compressed image format
# for 062-compress.py
compressed_image_format = "jpg"



# these values depend on the scanner model
# see also:
# scanimage --help --device-name="your_device_name"

# scan_mode = "24bit Color[Fast]"
scan_mode = "True Gray"
# scan_mode = "24bit Color[Fast]"

# "center aligned" is not working: scanimage failed with returncode -11
# scan_source = "Automatic Document Feeder(center aligned,Duplex)"
scan_source = "Automatic Document Feeder(left aligned,Duplex)"



# config for 013-scan-cover-fixed-colors.py

# TODO use a scanner that reports its serial number over USB
# see also
# doc/chat/ChatGPT-USB-Serial-Scanner-Comparison-20261204-1859.md
cover_scanner_calibration_file = "data/scanner-calibration/canon-canoscan-lide-100/sn-KDKD91310/012-fix-colors.calibration.json"



# --- Crop settings ---
do_crop = False
crop_size = (1580, 2480)
crop_x = 168
# x1, y1, x2, y2 = crop_box
crop_odd_box = (crop_x, 0, crop_x + crop_size[0], crop_size[1])
crop_even_box = (0, 0, crop_size[0], crop_size[1])



# Config for 015-level-cover.py

cover_lowthresh = 0.2
cover_highthresh = 0.9



# Config for 075-level.py

# TODO use different thresholds for text and images
# a too low text_lowthresh produces too much noise in black areas
# a too high images_lowthresh causes excessive tonal clipping
# use the OCR result to separate text and image regions
text_lowthresh = 0.3
images_lowthresh = 0.05

# --- Level / brightness normalization ---
# leveling is useful to remove noise
# from black and white areas in text
# but too much leveling causes too much loss in contrast
# in darkgray and lightgray areas in grayscale graphics
# lowthresh=0.3 is necessary to remove dither from black areas
# lowthresh and highthresh should be symmetrical (lowthresh + highthresh == 1)
# so contours are preserved
# todo: use different leveling values for text and graphics
# for graphics, we want lowthresh=0.05
# to preserve darkgray and lightgray areas in grayscale graphics
do_level = True
# lowthresh = 0.05
# lowthresh = 0.2
lowthresh = 0.3

# leveling is too destructive on images and colors
# so we keep the darkgray text on lightgray background
# do_level = False



# https://github.com/derf/feh
image_viewer = "feh"



# config for 0685-fill-white-pages.py

fill_white_pages_lightness_file = "0683-lightness.txt"

fill_white_pages_white_lightness_threshold = 99.99 / 100 # 99.99%



r'''
# config for 070-deskew.py

deskew_lightness_file = "0683-lightness.txt"

# Threshold to consider a page "white" (mean lightness close to 1)
# deskew_white_lightness_threshold = 99.99 / 100 # 99.99%
deskew_white_lightness_threshold = 99.95 / 100 # 99.95%
# deskew_white_lightness_threshold = 99.90 / 100 # 99.90%

# Threshold to consider a page "black" (mean lightness close to 0)
# black page with little white text can have 0.49 to 0.84
# black page with no text can have 0 to 0.68
deskew_black_lightness_threshold = 0.05 / 100 # 0.05%

# Threshold to consider a page "dark" (black page with white text)
# white page with lots of black text can have 0.80
deskew_dark_lightness_threshold = 25 / 100 # 25%

# dont deskew these pages
# automatic deskew can fail on pages with images and text
deskew_ignore_pages = []



# config for 072-deskew-fix-page-size.py

# expand the image size of small pages
deskew_fix_page_size_keep_small_pages = False
# keep the image size of small pages
# deskew_fix_page_size_keep_small_pages = True
'''



# config for 090-ocr.py

ocr_lang = "deu+eng" # german + english

# TODO? remove tessdata_dir in favor of tessdata_cache_dir
tessdata_dir = "tessdata_best"

tessdata_cache_dir = "$HOME/.cache/tessdata_best"

# file URL format: f"{base_url}/{lang}.traineddata"
# example file URL: f"{base_url}/eng.traineddata"
tessdata_base_url = "https://github.com/tesseract-ocr/tessdata_best/raw/main"



# Config for 100-hocr2epub.py
# Uncomment and edit the settings for your book. CLI options can override them.
# TODO generalize book metadata format
# copy Library Genesis?
# https://libgen.bz/json.php?object=e&addkeys=*&ids=209051179
# copy EPUB metadata format?
# https://www.w3.org/TR/epub-33/#sec-pkg-metadata
# see also
# https://isbndb.com/blog/book-metadata/

# title = ""
# subtitle = ""
# author = ""
# introducer = ""
# contributor = ""
# translator = ""
# subject = "" # ?
# # date = 2025
# edition = 1
# # extent = "123 pages"
# pages = 123
# publisher = ""
# store_url = "https://www.amazon.de/dp/0000000000"
# language = "de"  # German
# language = "en"  # English
# isbn = 0000000000000 # book number
# asin = ""
# doi = ""
# goodreads = 0 # goodreads.com book ID
# description = """
# """



github_repo_owner = ""
github_repo_name = ""

# main webhoster: github pages
canonical_url_base = f"https://{github_repo_owner}.github.io/{github_repo_name}/"

git_repo_mirror_urls = [
    f"https://github.com/{github_repo_owner}/{github_repo_name}",
    f"https://codeberg.org/{github_repo_owner}/{github_repo_name}",
    f"https://git.disroot.org/{github_repo_owner}/{github_repo_name}",
    # https://github.com/milahu/darknet-git-hosting-services
    f"http://gg6zxtreajiijztyy5g6bt5o6l3qu32nrg7eulyemlhxwwl6enk6ghad.onion/{github_repo_owner}/{github_repo_name}",
    f"http://git.dkforestseeaaq2dqz2uflmlsybvnq2irzn4ygyvu53oazyorednviid.onion/{github_repo_owner}/{github_repo_name}",
    f"http://it7otdanqu7ktntxzm427cba6i53w6wlanlh23v5i3siqmos47pzhvyd.onion/{github_repo_owner}/{github_repo_name}",
    f"http://gdatura24gtdy23lxd7ht3xzx6mi7mdlkabpvuefhrjn4t5jduviw5ad.onion/{github_repo_owner}/{github_repo_name}",
]

# https://github.com/milahu/darknet-git-hosting-services
git_repo_onion_hosts = {
    "righttoprivacy.onion": "gg6zxtreajiijztyy5g6bt5o6l3qu32nrg7eulyemlhxwwl6enk6ghad.onion",
    "darkforest.onion": "git.dkforestseeaaq2dqz2uflmlsybvnq2irzn4ygyvu53oazyorednviid.onion",
    "darktea.onion": "it7otdanqu7ktntxzm427cba6i53w6wlanlh23v5i3siqmos47pzhvyd.onion",
    "gdatura.onion": "gdatura24gtdy23lxd7ht3xzx6mi7mdlkabpvuefhrjn4t5jduviw5ad.onion",
}
