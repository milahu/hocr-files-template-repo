# USB Serial Scanner Comparison

**User:** Anonymous  
**Created:** 2026/12/4 18:50:40  
**Updated:** 2026/12/4 18:52:31  
**Exported:** 2026/12/4 18:59:37  
**Link:** [<https://chatgpt.com/c/6b12fd70-4518-83ea-a98e-d27b00adf7f1>](https://chatgpt.com/c/6b12fd70-4518-83ea-a98e-d27b00adf7f1)

## Prompt:

12/4/2026, 6:51:26 PM

which consumer-grade flatbed scanners report their serial number via USB?

on Linux, with the "lsusb" tool, for the iSerial field, i expect a non-zero value

bad example: my "Canon CanoScan LiDE 100" reports iSerial=0:

    $ lsusb -s 1:53 -v | grep -e idVendor -e idProduct -e iManufacturer -e iProduct -e iSerial
      idVendor           0x04a9 Canon, Inc.
      idProduct          0x1904 CanoScan LiDE 100
      iManufacturer           1 Canon
      iProduct                2 CanoScan
      iSerial                 0 

context: i need the scanner's serial number to select the correct data file for color calibration

## Response:

12/4/2026, 6:51:28 PM

> **Searched 22 websites**
>
> Worked for 8s

The important distinction is between a scanner having a physical serial number printed on its label and actually exposing that serial number through its **USB device descriptor (`iSerialNumber`)**.

For your color calibration use case, ideally the scanner should have:

- A non-zero `iSerial` field in `lsusb -v`.
- A unique serial number per physical unit, rather than a hardcoded string shared by all units of that model.
- A stable serial number across power cycles, USB ports and computers.
- Linux support, preferably through SANE.

Manufacturers rarely document the USB serial descriptor in their scanner specifications, so actual `lsusb -v` dumps are a much more reliable source of information.

## 1. Scanners with confirmed non-zero `iSerial`

I found actual Linux USB descriptor dumps for the following standalone flatbed scanners:

| Scanner | USB VID:PID | `iSerial` | Reported serial string |
|----|----|---:|----|
| **<Entity category="product" value="Canon CanoScan LiDE 300"/>** | `04a9:1913` | 3 | `46D4C3` <Cite ref="turn822230search5"/> |
| **<Entity category="product" value="Epson Perfection V19"/>** | `04b8:013c` | 3 | `VCCY123456` <Cite ref="turn822230search4"/> |
| <Entity category="product" value="HP ScanJet 3400C"/> | `03f0:0405` | 12 | `MT059B10JNTG` <Cite ref="turn822230search8"/> |

The Canon LiDE 300 looks particularly promising as a replacement for your LiDE 100.

### Canon CanoScan LiDE 300

The [Linux user report from February 2021](https://seguridad-agile.blogspot.com/2021/02/lidiando-con-un-scanner.html) also shows how the serial number can be incorporated into a SANE device identifier:

### Epson Perfection V19

A [LinuxQuestions discussion from October 2024](https://www.linuxquestions.org/questions/slackware-14/epsonscan2-6-7-70-basic_string-construction-from-null-is-not-valid-error-4175741923/page3.html) explicitly compares Epson scanners with and without USB serial numbers. The V19 is given as a positive example.

Note that these reports establish the presence of a serial string, but do not independently establish uniqueness across multiple physical units.

### Canon LiDE 400 - strongest evidence for per-unit uniqueness

For the **<Entity category="product" value="Canon CanoScan LiDE 400"/>** (`04a9:1912`), I found something even better: independent Linux kernel logs reporting different serial numbers for the same model.

| Source | Serial descriptor index | Serial string |
|----|---:|----|
| Debian mailing list, 2025 | 3 | `47FF49` <Cite ref="turn999600search0"/> |
| German Lazarus forum, 2025 | 3 | `4AB6E1` <Cite ref="turn999600search1"/> |
| Devuan forum, 2023 | 3 | `48702D` <Cite ref="turn999600search5"/> |

The Lazarus forum report also demonstrates that the serial number remains unchanged after reconnecting the scanner.

This makes the **LiDE 400 my preferred candidate for your application.**

### Epson Perfection V39

The **<Entity category="product" value="Epson Perfection V39"/>** (`04b8:013d`) also has a confirmed non-zero USB serial descriptor. A Linux user posted an `lsusb -v` dump in 2017 showing `iSerial = 3`, although they deliberately redacted the serial string. <Cite ref="turn999600search3"/>

## 2. Scanners confirmed NOT to report a USB serial number

For completeness, I also found negative examples.

| Scanner | USB VID:PID | `iSerial` |
|----|----|---:|
| <Entity category="product" value="Canon CanoScan LiDE 100"/> | `04a9:1904` | 0 <Cite ref="turn323248search1"/> |
| <Entity category="product" value="Canon CanoScan LiDE 220"/> | `04a9:190f` | 0 <Cite ref="turn822230search11"/> |
| <Entity category="product" value="Canon CanoScan LiDE 500F"/> | `04a9:221f` | 0 <Cite ref="turn323248search3"/> |
| <Entity category="product" value="Canon CanoScan LiDE 20"/> | `04a9:220d` | 0 <Cite ref="turn323248search2"/> |
| <Entity category="product" value="Epson Perfection V37/V370"/> | `04b8:014a` | 0 <Cite ref="turn822230search4"/> |
| <Entity category="product" value="Epson Perfection 1250"/> | `04b8:010f` | 0 <Cite ref="turn822230search1"/> |
| <Entity category="product" value="Epson Perfection 2400 Photo"/> | `04b8:011b` | 0 <Cite ref="turn822230search0"/> |
| <Entity category="product" value="Epson Perfection 2480/2580 Photo"/> | `04b8:0121` | 0 <Cite ref="turn822230search6"/> |

## 3. Retrieving the serial number programmatically on Linux

For your calibration software, you don't necessarily need to parse `lsusb` output or access the USB device directly.

Linux exposes the USB serial string through **sysfs**, normally without requiring root privileges.

You can enumerate all USB devices that expose a serial number:

Alternatively, using Python and PyUSB:

The sysfs approach has the advantage that it does not need to open the USB device.

## 4. Naming your color calibration files

I would use a composite identifier consisting of:

For example:

This avoids serial number collisions between manufacturers and models, and is independent of USB topology.

For color-critical applications, you could additionally encode the scanning resolution, scan mode and driver settings into the calibration filename.

## 5. Final recommendation

| Scanner          | USB serial support              | Recommendation         |
|------------------|---------------------------------|------------------------|
| Canon LiDE 400   | Confirmed across multiple units | **First choice**       |
| Canon LiDE 300   | Confirmed                       | Budget alternative     |
| Epson V19        | Confirmed                       | Good alternative       |
| Epson V39        | Confirmed                       | Good alternative       |
| Epson V39 II     | Not verified                    | Test before purchasing |
| HP ScanJet 3400C | Confirmed                       | Legacy hardware        |

Both the LiDE 300 and 400 also support eSCL scanning over IPP-over-USB. <Cite ref="turn999600search8"/>

**I would choose the Canon LiDE 400.** Unlike most of the other candidates, there is direct evidence of different physical units reporting different USB serial strings.

The remaining limitation is that these findings are based on publicly documented hardware observations, not manufacturer guarantees or my own physical hardware testing. I would verify the serial number on each purchased unit before registering its color calibration profile.

## Response:

12/4/2026, 6:51:35 PM

------------------------------------------------------------------------

Powered by [ChatGPT Exporter](https://www.chatgptexporter.com)
