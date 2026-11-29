# Save scan config as JSON

> modify the python script 040-scan-pages.py
>
> currently the script writes some input parameters to "{dst}/scanimage-args.txt" but that is not enough, instead, the script should write all relevant config values to a JSON file in dst, maybe "{dst}/config.json"
>
> "relevant config values" are config values like:
>
> - config.page_height_mm
> - unbinded page width: config.unbinded_page_width_mm etc
> - config.scan_mode
> - config.scan_source
> - config.scan_top_edge (especially this is useful so we can scan a book in multiple different directions, and later merge these different scans, with the rotation normalized to the book's reading order)
> - config.max_scan_width_mm
> - config.max_scan_height_mm
> - config.scan_resolution
> - config.scan_format
> - args.scanner_name
> - args.first_page
> - scanned_files
> - cmd (the full list of arguments used to run the "scanimage" program) (so far this has been written to scanimage-args.txt, but we no longer need that file, everything should be stored in config.json)
> - proc.returncode (the exit code of the "scanimage" program)
> - (... and maybe more, but dont blindly copy all config values, here we want only config values that are relevant to the scanning process)
>
> ideally the script should also write the scanner's hardware serial number, so we can apply to correct color calibration for each scanner. the script receives the scanner device name in args.scanner_name

<details><summary>2 previous messages</summary>

> I’ll trace how the script builds and runs `scanimage`, then add `config.json` and check how the selected scanner’s serial number can be resolved.
>
> <details><summary>Edited a file, ran 4 commands, searched the web</summary>
>
> - Ran `git status --short
> rg --files --hidden -g '!.git' | rg 'AGENTS.md|040-scan-pages|config|scanimage'
> ls -a`
>
> - Ran `for f in AGENTS.md ../AGENTS.md .agents/AGENTS.md; do if test -f "$f"; then cat "$f"; fi; done
> cat 040-scan-pages.py
> rg -n 'serial|scanimage-args|unbinded_page_width|scan_top_edge' --glob '*.py' --glob '*.md'`
>
> Searched the web for `Brother brscan5 scanner name brother5 bus1 dev4 Linux scanimage USB bus dev serial sysfs ...`
>
> - Ran `sed -n '20,205p' _shared.py
> sed -n '10,125p' 000-config.py
> rg -n 'brother5|epjitsu|scanimage -L' doc/hardware.txt doc/scanner-types.md readme.md
> command -v scanimage
> ls /sys/bus/usb/devices`
>
> - Wrote `./040-scan-pages.py` (+76 -4)
>
> - Ran `PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
> import json, os, runpy, subprocess, sys, tempfile
> from pathlib import Path
> from types import SimpleNamespace
> from unittest.mock import patch
> m = runpy.run_path("040-scan-pages.py")
> main = m["main"]
> with tempfile.TemporaryDirectory() as tmp:
>     root = Path(tmp)
>     usb = root / "usb"
>     device = usb / "1-2"
>     device.mkdir(parents=True)
>     for name, value in {"busnum": "1", "devnum": "4", "serial": "ABC123\n"}.items():
>         (device / name).write_text(value)
>     lookup = m["get_scanner_serial"]
>     assert lookup("brother5:bus1;dev4", usb) == "ABC123"
>     assert lookup("genesys:libusb:001:004", usb) == "ABC123"
>     assert lookup("net:host:brother5:bus1;dev4", usb) is None
>     assert lookup("brother5:bus1;dev5", usb) is None
>     config = SimpleNamespace(page_num_width=3, scan_format="jpg", scan_resolution=600,
>         scan_mode="Color", scan_source="ADF Duplex", scan_top_edge="bottom",
>         margined_scan_width_mm=125, margined_scan_height_mm=200, unrelated="ignore")
>     cwd = Path.cwd()
>     try:
>         for status in (0, 7, None):
>             work = root / str(status)
>             work.mkdir()
>             os.chdir(work)
>             def run(cmd):
>                 if status is None:
>                     raise FileNotFoundError("scanimage")
>                 batch = next(work.iterdir())
>                 for file in ("009.jpg", "008.jpg"):
>                     (batch / file).touch()
>                 return subprocess.CompletedProcess(cmd, status)
>             with patch.dict(main.__globals__, {
>                 "load_config": lambda: config,
>                 "get_scanner_serial": lambda name: lookup(name, usb),
>                 "get_image_viewer_argstr": lambda *args: "viewer",
>             }), patch.object(subprocess, "run", side_effect=run) as mocked, patch.object(
>                 sys, "argv", ["040-scan-pages.py", "brother5:bus1;dev4", "8"]
>             ):
>                 try:
>                     main()
>                 except FileNotFoundError:
>                     assert status is None
>             batch = next(work.iterdir())
>             metadata = json.loads((batch / "config.json").read_text())
>             assert metadata["cmd"] == mocked.call_args.args[0]
>             assert "--format=jpeg" in metadata["cmd"]
>             assert metadata["scan_format"] == "jpg"
>             assert metadata["scanner_serial"] == "ABC123"
>             assert metadata["first_page"] == 8
>             assert metadata["scan_top_edge"] == "bottom"
>             assert metadata["returncode"] == status
>             assert metadata["scanned_files"] == ([] if status is None else ["008.jpg", "009.jpg"])
>             assert "unrelated" not in metadata
>             assert not (batch / "scanimage-args.txt").exists()
>     finally:
>         os.chdir(cwd)
> print("Metadata and USB serial checks passed")
> PY
> git diff --check`
>
> </details>
</details>

[040-scan-pages.py](./040-scan-pages.py) now writes `config.json` in each scan batch directory, replacing `scanimage-args.txt`.

The JSON records page dimensions, post-unbinding widths when configured, scan settings and geometry, `scan_top_edge`, and the odd/even rotation angles. It also records the scanner name, first page, exact `scanimage` argument list, exit code, and sorted filenames relative to the batch directory. Failed scans still record any files they produced.

For local USB scanners with Brother `bus…;dev…` or SANE `libusb:…` device names, the script reads `scanner_serial` from Linux sysfs. It stores `null` when the serial is unavailable.

Verified with simulated successful scans, failed scans, launch failures, and USB serial lookups. A physical scan was not tested.

> the script should not store
>
> - config.rotate_odd and config.rotate_even (both these config values are derived from config.scan_top_edge)
> - args.scanner_name (because a "scanner name" like "brother5:bus1;dev3" is only valid as long as the scanner is connected to the computer, because "bus1;dev3" is the USB device address)
> - config.scan_margin (this config values is not used by the 040 script)
>
> currently the config key "scanner_serial" has the useless value "0001".
>
> - scanned_files: this is just redundant with the contents of the output directory. (but still, a number/count of scanned images could be useful as a simple integrity check in combination with config.first_page)
>
> the script should also store
>
> - the scanner's manufacturer name, for example "Brother"
> - the scanner's model name, for example "ADS-2400N"
> - the scanner's USB device ID, for example "04f9:03b7"
>
> ... based on the lsusb output
> ```
> $ lsusb -s 001:028 -v
>
> Bus 001 Device 028: ID 04f9:03b7 Brother Industries, Ltd ADS-2400N
> Negotiated speed: High Speed (480Mbps)
> Device Descriptor:
>   bLength                18
>   bDescriptorType         1
>   bcdUSB               2.00
>   bDeviceClass            0 [unknown]
>   bDeviceSubClass         0 [unknown]
>   bDeviceProtocol         0
>   bMaxPacketSize0        64
>   idVendor           0x04f9 Brother Industries, Ltd
>   idProduct          0x03b7 ADS-2400N
>   bcdDevice            1.00
>   iManufacturer           1 Brother
>   iProduct                2 ADS-2400N
>   iSerial                 3 E75518G8G235620
> ```
>
> ... but i dont know how a sane device name like "brother5:bus1;dev3" maps to a USB device address like "001:028". (but this should be a solvable problem!)

<details><summary>4 previous messages</summary>

> I’ll remove the redundant fields and check how Brother’s backend maps its device name to the USB descriptors shown by `lsusb`.
>
> <details><summary>Ran 9 commands, searched the web</summary>
>
> Searched the web for `Brother brscan5 "bus" "dev" "lsusb" device number scanner mapping libusb brscan5 bus1 dev3 ...`
>
> - Ran `scanimage -L
> lsusb
> command -v brsaneconfig5
> rg -n 'brother5|brscan5' /etc/sane.d /etc/opt/brother -g '*'`
>
> - Ran `scanimage -L
> lsusb`
>
> - Ran `command -v strace
> find /run/current-system/sw/lib -name '*brother*'
> readlink -f /run/current-system/sw/bin/brsaneconfig5
> ls -l /etc/sane.d
> for f in /sys/bus/usb/devices/*/idVendor; do if test "$(cat "$f")" = 04f9; then d=${f%/*}; cat "$d"/{busnum,devnum,idProduct,manufacturer,product,serial}; fi; done`
>
> - Ran `nm -D /run/current-system/sw/lib/sane/libsane-brother5.so | rg -i 'usb|bus'
> readlink -f /run/current-system/sw/lib/sane/libsane-brother5.so
> ls -l /etc/sane.d/dll.d
> rg -n 'ADS-2400N' /opt/brother /etc/opt/brother /nix/store/3i6rqpka5zc7j9b3xsm31dnp9yg0zn1w-brscan5-1.3.1-0 -g '*.ini' -g '*.cfg'`
>
> - Ran `rg --files --hidden /nix/store/3i6rqpka5zc7j9b3xsm31dnp9yg0zn1w-brscan5-1.3.1-0 | rg '\.so'
> scanimage --help | head -55`
>
> - Ran `nm -D /nix/store/3i6rqpka5zc7j9b3xsm31dnp9yg0zn1w-brscan5-1.3.1-0/opt/brother/scanner/brscan5/libLxBsUsbDevAccs.so.1.0.0 | rg -i 'usb|bus|device'`
>
> - Ran `objdump -d -C --start-address=0xbb62 --stop-address=0xbf78 /nix/store/3i6rqpka5zc7j9b3xsm31dnp9yg0zn1w-brscan5-1.3.1-0/opt/brother/scanner/brscan5/libLxBsUsbDevAccs.so.1.0.0 | rg 'call|cmp|and |shr|movz'`
>
> - Ran `p=/nix/store/3i6rqpka5zc7j9b3xsm31dnp9yg0zn1w-brscan5-1.3.1-0/opt/brother/scanner/brscan5/libsane-brother5.so.1.0.7
> nm -D "$p" | rg -i 'usb|sane_(open|get_devices)'
> strings "$p" | rg 'bus%|dev%|USB scanner'`
>
> - Ran `p=/nix/store/3i6rqpka5zc7j9b3xsm31dnp9yg0zn1w-brscan5-1.3.1-0/opt/brother/scanner/brscan5/libsane-brother5.so.1.0.7
> objdump -d --start-address=0x10101 --stop-address=0x10600 "$p" | rg -C 12 'get_bus_number|get_port_number|cmp.*4f9'
> for f in /sys/bus/usb/devices/1-*3/idVendor; do printf '%s ' "$f"; cat "$f"; done`
>
> </details>
>
> I found the mismatch. Brother’s `brscan5` backend uses the USB port number for `dev3`, while `lsusb` uses the assigned device number. On this machine, the Brother scanner is on port 3 and has device number 28. The old lookup matched the integrated camera at device number 3.
>
> <details><summary>Edited a file, ran a command</summary>
>
> - Wrote `./040-scan-pages.py` (+43 -24)
> - Ran `PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
> import json, os, runpy, subprocess, sys, tempfile
> from pathlib import Path
> from types import SimpleNamespace
> from unittest.mock import patch
>
> module = runpy.run_path("040-scan-pages.py")
> main = module["main"]
> lookup = module["get_scanner_usb_metadata"]
> scanner = "brother5:bus1;dev3"
> actual = lookup(scanner)
> assert actual["scanner_usb_id"] == "04f9:03b7", actual
> assert actual["scanner_model"] == "ADS-2400N", actual
> assert actual["scanner_manufacturer"] == "Brother", actual
> assert actual["scanner_serial"] == "E75518G8G235620", actual
> assert lookup("genesys:libusb:001:022")["scanner_usb_id"] == "04a9:1904"
> assert lookup("brother5:net1;dev0")["scanner_serial"] is None
>
> with tempfile.TemporaryDirectory() as tmp:
>     root = Path(tmp)
>     usb = root / "usb"
>     for name, vendor in (("1-1.3", "04f9"), ("1-2.3", "04f9"), ("1-3", "174f")):
>         device = usb / name
>         device.mkdir(parents=True)
>         (device / "idVendor").write_text(vendor)
>     assert lookup(scanner, usb)["scanner_usb_id"] is None
>
>     cfg = SimpleNamespace(page_num_width=3, scan_format="tiff", scan_resolution=600,
>         scan_mode="Color", scan_source="ADF Duplex", scan_top_edge="bottom",
>         rotate_odd=180, rotate_even=180, scan_margin=10,
>         margined_scan_width_mm=125, margined_scan_height_mm=200)
>     work = root / "work"
>     work.mkdir()
>     cwd = Path.cwd()
>     os.chdir(work)
>     try:
>         def run(cmd):
>             batch = next(work.iterdir())
>             for name in ("008.tiff", "009.tiff"):
>                 (batch / name).touch()
>             return subprocess.CompletedProcess(cmd, 7)
>         with patch.dict(main.__globals__, {"load_config": lambda: cfg,
>             "get_image_viewer_argstr": lambda *args: "viewer"}), patch.object(
>             subprocess, "run", side_effect=run
>         ) as mocked, patch.object(sys, "argv", ["040-scan-pages.py", scanner, "8"]):
>             main()
>         metadata = json.loads((next(work.iterdir()) / "config.json").read_text())
>         assert metadata["first_page"] == 8 and metadata["scanned_file_count"] == 2
>         assert metadata["scan_top_edge"] == "bottom" and metadata["returncode"] == 7
>         assert metadata["cmd"] == mocked.call_args.args[0]
>         assert all(metadata[key] == value for key, value in actual.items())
>         assert not metadata.keys() & {"rotate_odd", "rotate_even", "scanner_name", "scan_margin", "scanned_files"}
>     finally:
>         os.chdir(cwd)
> print("Live USB descriptor lookup, ambiguous port, and batch JSON checks passed")
> PY
> git diff --check
> git status --short --untracked-files=no`
>
> </details>
</details>

[040-scan-pages.py](./040-scan-pages.py) now records the scanner’s USB manufacturer, model, vendor/product ID, and hardware serial in `config.json`. I verified that `brother5:bus1;dev3` resolves to USB device `001:028` and reports `Brother`, `ADS-2400N`, `04f9:03b7`, and `E75518G8G235620`. Brother’s backend uses the USB port number for `dev3`. The old lookup used it as the device number and matched the integrated camera.

The JSON drops `rotate_odd`, `rotate_even`, `scan_margin`, and the standalone `scanner_name` field. It replaces `scanned_files` with `scanned_file_count` and retains `first_page`, `scan_top_edge`, and the exact command, including its `--device-name` argument.

Verified the hardware identity against the connected scanner and the JSON output with a simulated scan.
