# Query Scanner Serial Number

**User:** Anonymous  
**Created:** 2026/12/3 9:40:47  
**Updated:** 2026/12/3 9:54:08  
**Exported:** 2026/12/3 9:55:10  
**Link:** [<https://chatgpt.com/c/6b112b0e-f170-83eb-9573-84e667bbcda0>](https://chatgpt.com/c/6b112b0e-f170-83eb-9573-84e667bbcda0)

## Prompt:

12/3/2026, 9:42:01 AM

on Linux, how can i query the serial number of my flatbed scanner?

i have tried to use "lsusb" but that shows a serial number of zero...

so apparently the scanner does not report its serial number as it should.

are there other ways to get my scanner's serial number...?

for example, the expected serial number is "KDKD91310"

    $ lsusb | grep Canon
    Bus 001 Device 053: ID 04a9:1904 Canon, Inc. CanoScan LiDE 100

    $ lsusb -s 1:53 -v | grep -i serial
      iSerial                 0 

    $ lsusb -s 1:53 -v | grep -i 91310 | wc -l
    0

context: i need my scanner's serial number to select the correct color calibration data file for my scanner. (are there alternatives to the serial number?)

## Response:

12/3/2026, 9:42:04 AM

> **Searched 4 websites**
>
> Worked for a couple of seconds

Yes, there are alternatives worth investigating, both for retrieving the actual serial number and for uniquely identifying your scanner under Linux.

In your particular case, the output

does **not** mean that the scanner reports a serial number of `0`. It means that the USB device descriptor does not provide an index to a serial number string descriptor at all.

Consequently, standard USB enumeration cannot retrieve `KDKD91310`. However, this does not necessarily mean that the serial number isn't stored somewhere internally in the scanner.

For your color calibration use case, there are two distinct approaches:

- Retrieve the actual factory-assigned serial number using a scanner-specific protocol.
- Establish an alternative, persistent identifier and associate it with the correct color calibration file.

## 1. Retrieving the actual serial number

Your <Entity value="Canon CanoScan LiDE 100" category="product"/> uses the Genesys Logic GL847 chipset and is supported by the `genesys` backend of SANE. \<Cite refs={\["turn797595search0","turn797595search1"\]}/\>

Potentially, the serial number could be stored in an internal EEPROM or another non-volatile memory.

However, I could not find a documented method of retrieving the factory serial number for this particular scanner.

You could investigate the following:

**Query the SANE backend:**

**Enable detailed debugging output:**

Then search the output:

**Investigate the SANE source code:**

The most promising approach to further reverse engineering would be capturing the USB communication of the original Canon Windows driver using USBPcap and Wireshark, particularly if Canon's software displays the serial number.

None of these methods is guaranteed to work. It is entirely possible that the serial number exists only on the physical label.

## 2. Alternative identifiers under Linux

For your particular application, there are several alternatives.

| Identifier | Persistent | Distinguishes identical scanners |
|----|----|----|
| USB vendor/product ID | Yes | No |
| USB bus/device number | No | Temporarily |
| USB physical port path | Yes, for unchanged topology | Yes, by location |
| USB descriptor hash | Usually | Not necessarily |
| Manually assigned identifier | Yes | Yes, with manual association |
| Optical sensor fingerprint | Potentially | Potentially |

### A. Use the USB physical port as an identifier

This is probably the easiest practical solution.

Look for the following properties:

You can retrieve just the physical path using:

An example result might be:

Unlike the USB device number (`053`), this identifier normally remains unchanged after disconnecting, reconnecting or rebooting, provided you use the same physical USB port and hub topology.

You could then maintain a mapping such as:

The obvious disadvantage is that it identifies the **location of the scanner rather than the scanner itself**.

### B. Assign your own serial number using a udev rule

You can associate the actual serial number with a specific USB port using a custom udev property.

First determine the kernel device path:

Example output:

Create the file:

With the following contents (replace `1-3.2` with your actual device path):

Reload the rules:

Disconnect and reconnect the scanner.

You can now query your assigned serial number:

Expected output (adjust the USB device number after reconnecting):

This does not modify the scanner's firmware or USB descriptors. It simply adds a persistent association on the Linux side.

## 3. A more interesting alternative: fingerprinting the optical sensor

If you want to distinguish multiple physically identical scanners, independently of their USB ports, there is another potentially interesting approach.

**Use the scanner's own optical imperfections as a hardware fingerprint.**

Individual scanners can exhibit slightly different characteristics, including:

- Photo-response non-uniformity (PRNU).
- Dark signal non-uniformity (DSNU).
- Defective or unusually sensitive sensor pixels.
- Individual RGB channel sensitivity variations.
- Pixel-specific gain and offset calibration coefficients.

These characteristics could potentially be used to distinguish two scanners of exactly the same model.

Interestingly, this is closely related to your color calibration application.

A possible implementation would be:

<box border radius="lg" padding={3} gap={2}>
  <box background="surface-secondary" radius="md" padding={3} align="center">
    **Connect unknown scanner**
    <caption>USB ID: 04a9:1904</caption>
  </box>
  <row justify="center"><icon name="arrow-down" color="secondary" size="lg"/></row>
  <box border radius="md" padding={3} align="center">
    **Read optical calibration data**
    <caption>Per-pixel RGB gain and offset values</caption>
  </box>
  <row justify="center"><icon name="arrow-down" color="secondary" size="lg"/></row>
  <box border radius="md" padding={3} align="center">
    **Extract sensor fingerprint**
    <caption>Normalize and compare characteristic patterns</caption>
  </box>
  <row justify="center"><icon name="arrow-down" color="secondary" size="lg"/></row>
  <grid columns={2} gap={2}>
    <grid-item>
      <box border radius="md" padding={2} align="center">
        <icon name="check-circle" color="success" size="lg"/>
        **Known scanner**
        <caption>Load matching ICC profile</caption>
      </box>
    </grid-item>
    <grid-item>
      <box border radius="md" padding={2} align="center">
        <icon name="help-circle" size="lg"/>
        **Unknown scanner**
        <caption>Request new calibration</caption>
      </box>
    </grid-item>
  </grid>
</box>

The Genesys backend already performs internal scanner calibration, so some of the necessary data may already be available within the backend.

Check which calibration options your installed version exposes:

You can also inspect existing calibration cache files:

Historically, the Genesys backend has used model names or logical USB device names for its calibration cache files, rather than factory serial numbers. <Cite ref="turn797595search12"/>

I would not simply calculate a SHA-256 hash of the raw calibration data, though. Temperature, illumination, sensor noise and aging may cause the values to change between measurements.

Instead, you could use normalized cross-correlation or another similarity metric to match the measured fingerprint against previously registered scanners.

This is an experimental approach that I have not verified on the LiDE 100, but it could be particularly interesting if you are developing your own scanner calibration software.

## 4. Comparison of the available approaches

| Method                              | Effort   | Independent of USB port  |
|-------------------------------------|----------|--------------------------|
| USB vendor/product ID               | Very low | Yes, but not unique      |
| USB physical path                   | Very low | No                       |
| Custom udev serial number           | Low      | No                       |
| Reverse-engineering EEPROM access   | High     | Yes, if serial is stored |
| Optical sensor fingerprinting       | High     | Potentially yes          |
| Manually reading the physical label | Very low | Yes                      |

## My recommendation

If you have only one scanner of each model, simply use the vendor/product ID (`04a9:1904`) to select your color profile.

If you have multiple scanners of the same model, use a custom udev property associated with the physical USB port.

However, if you are developing software that needs to **automatically recognize individual scanners regardless of which computer or USB port they are connected to**, I would investigate optical sensor fingerprinting.

The advantage of this last approach is that you would be identifying the actual optical system for which the color calibration was created, rather than merely identifying its USB controller.

## Prompt:

12/3/2026, 9:47:49 AM

# Selected text:

## Selection 1

The most promising approach to further reverse engineering would be capturing the USB communication of the original Canon Windows driver using USBPcap and Wireshark, particularly if Canon's software displays the serial number.

None of these methods is guaranteed to work. It is entirely possible that the serial number exists only on the physical label.

## My request:

yes, that sounds like the best path forward to me, because i really want to query the serial number from my scanner, so i dont want any overrides or workaround or manual IDs or ephemeral USB IDs...

what about canon flatbed scanners in general? do they (especially with the original drivers) report their serial number via USB?

## Response:

12/3/2026, 9:47:54 AM

> **Searched 10 websites**
>
> Worked for 8s

The important distinction is whether Canon scanners expose their serial numbers through:

- **Standard USB descriptors** - accessible through `lsusb`, independently of the installed driver.
- **A proprietary Canon USB command** - potentially accessible only through the original Canon driver or by reverse-engineering its communication.
- **Internal non-volatile memory** - potentially readable through chipset-specific commands, even if Canon's own software does not normally retrieve it.

The second and third possibilities are particularly interesting for your application.

Installing the original Canon Windows driver would not ordinarily change the `iSerial` USB descriptor. However, the driver could retrieve the actual factory serial number through a separate USB control or bulk transfer.

## 1. What I found about Canon flatbed scanners

### CanoScan LiDE 100: the missing serial number is intentional or model-specific

I found two independent reports confirming exactly the same behavior as your scanner:

- A [SANE developer mailing list discussion from 2009](https://www.mail-archive.com/sane-devel%40lists.alioth.debian.org/msg24482.html), concerning the original reverse engineering of the LiDE 100.
- A [Linux scanner investigation from 2025](https://sargonsei.altervista.org/bash-33/).

Both report:

\<Cite refs={\["turn940748search0","turn940748search7"\]}/\>

This strongly suggests that your particular scanner is not defective in this regard.

### An interesting discovery in an original Canon service manual

I found something potentially relevant in the service manual for the older <Entity value="Canon CanoScan FB 630U" category="product"/>.

Canon describes a service utility with a **Scanner Information** function that displays the following information:

- Device Internal Name
- Vendor Description
- Device Description
- Port Name
- Local Name

Interestingly, Canon describes the Device Internal Name as:

> Serial No. of the imaging device recognized by Windows.

Source: [Canon CanoScan FB 630U Service Manual, chapter 5, page 5-13](https://canon.manymanuals-pt.com/scanner-transparancy-adapters/canoscan-fb-630u/service-manual-32013/111). <Cite ref="turn940748search1"/>

Unfortunately, this is not conclusive evidence that the utility retrieves the actual factory serial number. It could simply be a Windows-generated device instance identifier.

Nevertheless, **Canon's service and diagnostic utilities might be even more interesting to reverse-engineer than the ordinary scanning software.**

### What about newer Canon LiDE scanners?

Canon's official documentation for the following models explicitly directs users to the physical label when looking for the serial number:

| Scanner                                                | USB VID:PID |
|--------------------------------------------------------|-------------|
| <Entity category="product" value="CanoScan LiDE 100"/> | `04a9:1904` |
| <Entity category="product" value="CanoScan LiDE 110"/> | `04a9:1909` |
| <Entity category="product" value="CanoScan LiDE 120"/> | `04a9:190e` |
| <Entity category="product" value="CanoScan LiDE 200"/> | `04a9:1905` |
| <Entity category="product" value="CanoScan LiDE 210"/> | `04a9:190a` |
| <Entity category="product" value="CanoScan LiDE 220"/> | `04a9:190f` |
| <Entity category="product" value="CanoScan LiDE 300"/> | `04a9:1913` |
| <Entity category="product" value="CanoScan LiDE 400"/> | `04a9:1912` |

Canon also confirms the four-letter, five-digit serial number format, consistent with your `KDKD91310`. \<Cite refs={\["turn940748search2","turn940748search3"\]}/\>

I have not found documentation confirming that any of these LiDE models expose their factory serial number through proprietary USB commands.

There is, however, a useful public repository for investigating the standard USB descriptors of other scanners:

**[github.com/linuxhw/LsUSB](https://github.com/linuxhw/LsUSB)**

It contains real USB descriptor dumps collected from numerous Linux installations, including dozens of Canon flatbed scanners. <Cite ref="turn940748search5"/>

## 2. Try querying the serial number through TWAIN

Before reverse-engineering the USB protocol, I would investigate this route.

The TWAIN specification actually defines a capability specifically for querying a scanner's serial number:

It can be queried using:

The expected value type is `TWTY_STR255`.

If Canon implemented this capability in its original ScanGear TWAIN driver, you might be able to retrieve the serial number directly.

You could use the open-source [TWAIN sample applications](https://github.com/twain/twain-samples) to query the capabilities supported by the Canon driver.

Windows Image Acquisition (WIA) also defines a corresponding property:

These are particularly promising entry points because they explicitly request a serial number, rather than relying on the driver to retrieve one during normal scanning.

Neither property is guaranteed to be implemented or to contain the factory serial number.

## 3. You can capture the Windows driver's USB traffic entirely under Linux

You do not actually need a physical Windows installation or USBPcap.

You can run Windows in a virtual machine using USB passthrough and capture the USB communication directly on the Linux host using `usbmon`.

<box border radius="lg" padding={3} gap={1}>
  <svg viewBox="0 0 340 280" width="100%">
    <rect x="10" y="5" width="320" height="215" rx="10" fill="#888888" fillOpacity=".06" stroke="#888888" strokeDasharray="5 4"/>
    <text x="22" y="23" fontSize="11" fill="currentColor">Linux host</text>
    <rect x="27" y="36" width="185" height="108" rx="7" fill="#6489c8" fillOpacity=".09" stroke="#6489c8"/>
    <text x="119" y="54" textAnchor="middle" fontSize="11" fill="currentColor">Windows virtual machine</text>
    <rect x="40" y="65" width="159" height="26" rx="4" fill="#6489c8" fillOpacity=".15" stroke="#6489c8"/>
    <text x="119" y="82" textAnchor="middle" fontSize="11" fill="currentColor">TWAIN test application</text>
    <path d="M119 91 V101" stroke="currentColor" strokeOpacity=".6"/>
    <rect x="40" y="101" width="159" height="29" rx="4" fill="#6489c8" fillOpacity=".15" stroke="#6489c8"/>
    <text x="119" y="119" textAnchor="middle" fontSize="11" fill="currentColor">Canon ScanGear driver</text>
    <path d="M119 144 V162" stroke="currentColor" strokeOpacity=".7"/>
    <rect x="40" y="162" width="159" height="34" rx="5" stroke="#888" fill="#888" fillOpacity=".1"/>
    <text x="119" y="183" textAnchor="middle" fontSize="11" fill="currentColor">USB passthrough</text>
    <rect x="229" y="73" width="88" height="70" rx="5" stroke="#169b80" fill="#169b80" fillOpacity=".09"/>
    <text x="273" y="96" textAnchor="middle" fontSize="12" fontWeight="bold" fill="currentColor">Wireshark</text>
    <text x="273" y="116" textAnchor="middle" fontSize="11" fill="currentColor">usbmon1</text>
    <path d="M119 196 V238" stroke="currentColor" strokeWidth="2"/>
    <path d="M119 209 H273 V143" stroke="#169b80" strokeWidth="1.5" strokeDasharray="4 3" fill="none"/>
    <path d="M268 150 L273 143 L278 150" fill="none" stroke="#169b80"/>
    <rect x="40" y="238" width="159" height="36" rx="6" stroke="#888" fill="#888" fillOpacity=".1"/>
    <text x="119" y="253" textAnchor="middle" fontSize="11" fontWeight="bold" fill="currentColor">Canon LiDE 100</text>
    <text x="119" y="266" textAnchor="middle" fontSize="10" fill="currentColor">Physical USB scanner</text>
  </svg>
  <caption>Capture the original Canon driver's USB communication without leaving Linux.</caption>
</box>

Enable USB monitoring:

List the available capture interfaces:

Since your scanner is on USB bus 001:

Start the capture **before connecting the scanner to the virtual machine**.

Then perform the following operations under Windows:

1.  Connect the scanner.
2.  Install the original Canon driver.
3.  Open ScanGear.
4.  Open any device information or diagnostic dialogs.
5.  Query `CAP_SERIALNUMBER` through TWAIN.
6.  Perform a calibration.
7.  Perform a preview scan.
8.  Close the application.

Stop the capture afterwards.

## 4. Search the USB traffic for your serial number

Because you already know the expected serial number, you have a significant advantage when reverse-engineering the protocol.

Your serial number could be transmitted using several encodings:

| Encoding  | Hexadecimal representation                              |
|-----------|---------------------------------------------------------|
| ASCII     | `4b 44 4b 44 39 31 33 31 30`                            |
| UTF-16 LE | `4b 00 44 00 4b 00 44 00 39 00 31 00 33 00 31 00 30 00` |
| UTF-16 BE | `00 4b 00 44 00 4b 00 44 00 39 00 31 00 33 00 31 00 30` |

In Wireshark, try these display filters.

**ASCII:**

**UTF-16 LE:**

**Just the serial number prefix:**

You can also search the entire captured frame rather than just the USB payload:

Or use Python to search the raw capture file:

If you find a match in a device-to-host transfer, you can investigate the preceding host-to-device commands and eventually reproduce the relevant transaction using `libusb` or PyUSB.

A negative result would not conclusively establish that the serial number is absent. It could be encoded differently, split across transfers, or simply never requested.

## 5. Investigate the scanner's actual hardware

If the original driver does not retrieve the serial number, I would investigate the scanner's PCB.

Interestingly, the original 2009 SANE developer discussion contains a photograph of the LiDE 100 circuit board:

[Original CanoScan LiDE 100 PCB photograph](http://web.media.mit.edu/~mhirsch/canon_lide_100.jpg)

This might help identify whether the scanner has a separate EEPROM or other non-volatile memory.

Typical components worth looking for include:

- `24Cxx` - I²C EEPROM.
- `93Cxx` - Microwire EEPROM.
- `25xx` - SPI EEPROM or flash.
- `25Qxx` - SPI NOR flash.

If such a component exists, the next question is whether the Genesys controller exposes read access to it through USB.

I would avoid experimenting with undocumented write commands, since those could overwrite factory calibration data or damage the scanner's configuration.

## 6. My assessment

| Investigation                         | Priority    |
|---------------------------------------|-------------|
| Query TWAIN `CAP_SERIALNUMBER`        | Very high   |
| Query WIA serial number property      | Very high   |
| Capture original Canon driver traffic | Very high   |
| Investigate Canon service utilities   | High        |
| Reverse-engineer ScanGear DLLs        | High        |
| Inspect PCB for non-volatile memory   | Medium      |
| Read EEPROM directly                  | Last resort |

**I would start with TWAIN's `CAP_SERIALNUMBER` capability while simultaneously capturing the USB traffic.**

That gives you a targeted experiment instead of having to reverse-engineer thousands of unrelated USB transactions.

The fundamental uncertainty remains whether Canon ever programmed `KDKD91310` into the scanner's electronics. I have not found positive evidence that it did, but neither have I found evidence ruling it out. If the serial number is electronically stored and accessible, this approach offers a reasonable chance of discovering how to retrieve it natively under Linux.

## Prompt:

12/3/2026, 9:53:54 AM

# Selected text:

## Selection 1

2.  Try querying the serial number through TWAIN

## My request:

> 2\. Try querying the serial number through TWAIN

ok, do you know existing TWAIN software i can run on linux? or does TWAIN run only on windows?

## Response:

12/3/2026, 9:53:57 AM

> **Searched 8 websites**
>
> Worked for a couple of seconds

**TWAIN is not exclusively a Windows technology.** There is an official, open-source TWAIN implementation for Linux.

However, TWAIN consists of three separate components:

- **Application:** The software that requests scanner information or initiates scanning.
- **Data Source Manager (DSM):** The intermediary between the application and the scanner driver.
- **Data Source (DS):** The actual scanner-specific TWAIN driver.

The problem in your case is the third component. Even if you run a native Linux TWAIN application, you still need a TWAIN driver capable of communicating with your Canon LiDE 100.

Installing a Linux TWAIN implementation alone will not give you access to Canon's proprietary scanner commands.

## 1. Existing native Linux TWAIN software

There are two official open-source projects maintained by the TWAIN Working Group:

| Project | Purpose |
|----|----|
| [twain/twain-dsm](https://github.com/twain/twain-dsm) | Cross-platform TWAIN Data Source Manager |
| [twain/twain-samples](https://github.com/twain/twain-samples) | TWAIN test application and virtual scanner driver |

Both support Linux and are available as source code. \<Cite refs={\["turn961113search0","turn961113search3"\]}/\>

You can obtain them with:

Under Linux, the default installation locations are:

The `.ds` files are native Linux shared libraries implementing scanner-specific drivers. <Cite ref="turn961113search11"/>

You can also enable TWAIN logging:

Unfortunately, I am not aware of a native Canon TWAIN driver for the LiDE 100.

## 2. What about Wine?

Wine implements TWAIN support through its `twain_32.dll`, using SANE as its scanner backend.

However, this is not what you want for your investigation.

<card gap={3}>
  <title size="sm">Wine's normal scanning architecture</title>
  <box border radius="md" padding={2} align="center">Windows TWAIN application</box>
  <row justify="center"><icon name="arrow-down" color="secondary"/></row>
  <box border radius="md" padding={2} align="center">Wine TWAIN implementation</box>
  <row justify="center"><icon name="arrow-down" color="secondary"/></row>
  <box border radius="md" padding={2} align="center">Linux SANE / Genesys backend</box>
  <row justify="center"><icon name="arrow-down" color="secondary"/></row>
  <box border radius="md" padding={2} align="center">Canon LiDE 100</box>
  <caption>Does not normally use Canon's proprietary scanner protocol implementation.</caption>
</card>

You could attempt to install the original Canon ScanGear driver under Wine, but Wine generally cannot run the Windows kernel-mode USB drivers that such software may depend on.

I have not verified whether this particular Canon driver works under Wine.

## 3. TWACKER - probably exactly the tool you need

**TWACKER** is a TWAIN diagnostic and testing application from the TWAIN Working Group.

It allows you to interactively send individual TWAIN operations and inspect the returned values without having to write your own application.

- [TWAIN Working Group website](https://twain.org/)
- [TWAIN sample applications on GitHub](https://github.com/twain/twain-samples)

The Windows TWACKER application is particularly suitable for testing:

You should also query:

This returns the capabilities advertised by the scanner driver, allowing you to determine whether Canon explicitly supports the serial number query.

## 4. Which approach is best for your investigation?

| Approach                        | Runs on Linux | Uses original Canon driver |
|---------------------------------|---------------|----------------------------|
| Native TWAIN sample application | Yes           | No known compatible driver |
| TWACKER under Wine              | Potentially   | Uncertain                  |
| TWAIN-to-SANE bridge            | Yes           | No                         |
| Windows VM with USB passthrough | Yes, as host  | Yes                        |

For your purpose, I would use the following setup:

<card gap={1}>
  <box border radius="md" padding={3} align="center">
    **TWACKER (Windows VM)**
    <caption>CAP_SERIALNUMBER / MSG_GET</caption>
  </box>
  <row justify="center"><icon name="arrow-down" color="secondary"/></row>
  <box border radius="md" padding={3} align="center">
    **Original Canon ScanGear driver**
  </box>
  <row justify="center"><icon name="arrow-down" color="secondary"/></row>
  <box border radius="md" padding={3} align="center">
    **USB passthrough**
  </box>
  <row align="center" justify="center">
    <icon name="arrow-down" color="secondary"/>
    <icon name="arrow-right" color="secondary"/>
    <box background="surface-secondary" radius="md" padding={2}>
      **Linux usbmon**
      <caption>Wireshark capture</caption>
    </box>
  </row>
  <box border radius="md" padding={3} align="center">
    **Canon LiDE 100**
  </box>
</card>

Make sure that TWACKER and the Canon TWAIN driver have matching architectures (32-bit or 64-bit). For an older scanner like yours, the 32-bit version is worth trying first.

If TWACKER successfully returns `KDKD91310`, you can examine the USB capture to determine exactly how the original driver retrieved it.

**TWAIN itself is an API, not a USB communication protocol.** Ultimately, you don't need TWAIN on Linux at all. You only need it temporarily as a research tool to discover the proprietary USB transaction, which you could then implement directly using `libusb` or PyUSB.

## Response:

12/3/2026, 9:53:58 AM

------------------------------------------------------------------------

Powered by [ChatGPT Exporter](https://www.chatgptexporter.com)
