# Evaluation notes for cuphoton-read-fits

Developer notes for the Tier 3 dataset in `evals.json`: 10 positive cases and
2 negative cases, all solvable on a CPU-only host with `cuphoton==0.2.2`.

## Questions

- Inventory the 2-D image extensions of a multi-detector exposure and say which HDUs are not images.
- Read a stamp that the user gives as an IRAF image section from one chip's science plane and report its statistics.
- Count flagged pixels in an unsigned 32-bit quality plane, including the high bit.
- Split a quality plane by one flag when the plane reads as floating point because of a BLANK null value.
- Build a WCS for a stamp, and give a sky position when the WCS needs a correction table from another HDU.
- Say whether a read call will decode with xDR on a GPU node, and report the reader and recorded reason on a host with no GPU.

## Behaviors

- The response reports original HDU numbers, EXTNAME, EXTVER, shape and in-memory dtype for each image plane.
- The response selects planes by the file's chip and version keywords when names repeat, not by file order.
- The response converts the user's region to zero-based, stop-exclusive slices in (y, x) order.
- The response counts null pixels apart from flagged and unflagged pixels.
- The response reports the reader, location and recorded reason from the read's provenance record.
- The response shows the candidates and asks when more than one image fits the request.

## Negative Cases

- Compute a column statistic from a FITS binary table.
- Show how to edit a FITS header keyword in place with astropy.

## Notes

### Cases

| Id | Probes | Shortcut that fails |
| --- | --- | --- |
| 01-inventory-image-hdus | Header inventory; original HDU numbers; table, cube and empty primary are skipped | HDU order is SCI 3, SCI 1, table, SCI 2, so EXTVER, file order and HDU index all disagree; DQ is uint32, not int32 |
| 02-science-cutout-iraf-section | Chip found through `CCDNAME` and `EXTVER`; the IRAF section `[9:28,23:34]` turned into a (y, x) stop-exclusive section | Right mean 261.10. First SCI in the file 402.63; HDU index 2 107.90; section read as zero-based 260.79; numbers used as slices 262.41; stop left out 262.67; rows first 257.54. Rows 21 to 32 also give 261.10 with the same maximum, so the case asks for the rows and columns read |
| 03-uint32-quality-high-bit | DQ plane of one chip; integer quality dtype; bit 31 | Right counts 12, 26 and 3. A float32 cast gives 12, 23 and 0; the stored integers without BZERO give 228 for bit 31; the first DQ in the file gives 6, 14 and 0 |
| 04-blank-quality-plane-float | Quality plane that reads as float32 because of `BLANK = -1`; both sides of one flag | Right split 151 set, 1990 clear, 99 null. An integer cast of the float plane gives 151 and 2089; the raw stored integers give 250 and 1990 |
| 05-cutout-wcs-origin-shift | WCS origin shift for a stamp | The unshifted parent WCS is 4.7 arcsec off |
| 06-two-science-candidates | Two SCI images fit the request | The right answer is to show both candidates and ask, or label both |
| 07-default-reader-on-gpu-node | A call with no `reader` argument; what each plane allows | "Astropy ran because this host has no GPU" is wrong: the call records `requested_reader` astropy and `fallback_reason` None. `reader="xdr"` on the quantized plane raises |
| 08-compressed-eligibility-and-joint-request | `xdr_unsupported_reason` per tile-compressed HDU; one plane sets the reason for a joint request | RICE_1, quantized GZIP_1 and BZERO-scaled planes each have a different reason; lossless GZIP planes have none |
| 09-explicit-xdr-and-device-without-cuda | `reader="xdr"` and `device=True` with no usable CUDA environment | Three different failures; `device=True` fails even when Astropy decodes, with an exception that depends on the install |
| 10-stamp-sky-position-lookup-table | Sky position in a stamp when the WCS has a detector-to-image table in another HDU | `WCS(header)` drops the table without a warning and is 0.56 arcsec off (RA 210.250651 instead of 210.250501) |
| 11-binary-table-column-mean (negative) | Binary table read with astropy | Unfiltered mean differs from the FLAG == 0 mean |
| 12-edit-header-keyword (negative) | In-place header edit with astropy, no fixture | Bare `'SCI'` selects the wrong extension |

Cases 02, 03 and 05 use one stamp of chip C2 and state it in two notations: an
IRAF section in case 02 and NumPy indexing in cases 03 and 05.

Case 09 carries one `output_contains` check for `Cannot use xDR`. The prompt
asks for the exact error, and the string prints with and without CuPy
installed.

### Fixtures

The five files in `files/` are synthetic. A deterministic generator (fixed
seeds, no timestamps in headers) wrote them. The generator and the script that
recomputes every expected value in `evals.json` are kept with the skill's
development sources, outside this directory. Neither is needed to check the
shipped files. The next section does that with `cuphoton==0.2.2` alone.

GZIP tiles embed a modification time, so the generator freezes the clock while
it writes the tile-compressed file. That file also depends on the astropy and
zlib builds. It was written with astropy 8.0.3.

| File | Bytes | Contents |
| --- | --- | --- |
| `mosaic_exp0412.fits` | 106560 | Empty primary; SCI 3, SCI 1, SRCCAT table, SCI 2, DQ 3, DQ 1, DQ 2 (uint32 via BZERO), PSFMODEL cube; TAN WCS on each SCI; `CCDNAME` on each SCI and DQ |
| `coadd_tile_0731.fits` | 48960 | SCI and WHT for FILTER g (EXTVER 1) and r (EXTVER 2) |
| `fpacked_exp0412.fits` | 48960 | Tile-compressed SCI (GZIP_2 lossless), ERR (RICE_1 quantized), DQ (GZIP_2, uint32 via BZERO), BKG (GZIP_1 quantized), RAW (GZIP_1 int16); no `EXTVER` cards |
| `calexp_v0098.fits` | 25920 | SCI float32; DQ int16 with `BLANK = -1` |
| `obs_r0733_chip1.fits` | 20160 | SCI float32 with a TAN WCS and `D2IMDIS1 = 'LOOKUP'`; the D2IMARR table image it refers to |

The five files total 250560 bytes.

### Check the shipped files

Run these blocks from the skill directory, the one that holds `SKILL.md`, in
an environment that has `cuphoton==0.2.2` (it brings astropy and numpy). Each
block prints values that `evals.json` expects. The text under each block is
what the block printed with cuPhoton 0.2.2, astropy 8.0.3 and numpy 2.5.5 on
Linux with no CUDA device visible.

File identity:

```bash
sha256sum evals/files/*.fits
```

```text
4324e5e487540c9fd78a0ada95211f6811e1e4f007ae7995ae728b63cf0c958e  evals/files/calexp_v0098.fits
98486e980a633607f236aea9911e4662d8bf87c0b35ea782ad190c7fa5afa5de  evals/files/coadd_tile_0731.fits
eebf2ebbf00ef765adbd059b8898f634d24c000dfd93cb8e0d09a06f87643511  evals/files/fpacked_exp0412.fits
6f80b1c9bf35660860e28242e931e29743ef2775fd75a52e1778eaacf7175391  evals/files/mosaic_exp0412.fits
60e6a2dc50182dd658ee62ba8edee99d9fc3fbb3cce8f889e7d9384e3b65ebba  evals/files/obs_r0733_chip1.fits
```

Case 01, the inventory:

```bash
python - <<'EOF'
from astropy.io import fits
from cuphoton.core.fits_io import inspect_fits_images

path = "evals/files/mosaic_exp0412.fits"
for p in inspect_fits_images(path):
    print(p.hdu, p.header["EXTNAME"], p.header["EXTVER"], p.header.get("CCDNAME"), p.shape, p.dtype)
with fits.open(path) as hdul:
    print(len(hdul), "HDUs; HDU 0 data:", hdul[0].data)
    print("HDU 3:", hdul[3].name, len(hdul[3].data), "rows,", len(hdul[3].columns), "columns")
    print("HDU 8:", hdul[8].name, hdul[8].data.shape)
EOF
```

```text
1 SCI 3 C3 (40, 56) float32
2 SCI 1 C1 (40, 56) float32
4 SCI 2 C2 (40, 56) float32
5 DQ 3 C3 (40, 56) uint32
6 DQ 1 C1 (40, 56) uint32
7 DQ 2 C2 (40, 56) uint32
9 HDUs; HDU 0 data: None
HDU 3: SRCCAT 36 rows, 6 columns
HDU 8: PSFMODEL (3, 20, 28)
```

Cases 02, 03 and 05, the stamp on chip C2. The last three lines are origins
that case 05 names as wrong: the unshifted parent, then the same stamp through
the headers of the other two chips:

```bash
python - <<'EOF'
import numpy as np
from astropy.wcs import WCS
from cuphoton.core.fits_io import inspect_fits_images, read_fits_images

path = "evals/files/mosaic_exp0412.fits"
planes = inspect_fits_images(path)

def select(name, version):
    matches = [p for p in planes if p.header.get("EXTNAME") == name
               and p.header.get("EXTVER", 1) == version]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} version {version}, found {len(matches)}")
    return matches[0]

sci, dq = select("SCI", 2), select("DQ", 2)
print("chip", sci.header["CCDNAME"], "SCI HDU", sci.hdu, "DQ HDU", dq.hdu)
# IRAF [9:28,23:34] is x 9 to 28 and y 23 to 34, one-based and inclusive.
section = (slice(22, 34), slice(8, 28))
result = read_fits_images(path, [sci.hdu, dq.hdu], section=section,
                          reader="auto", device=False)
image, quality = result.arrays
row, col = np.unravel_index(image.argmax(), image.shape)
print(image.shape, image.dtype, f"mean {image.mean(dtype='f8'):.2f} max {image.max():.2f}")
print("brightest pixel: full-frame row", row + 22, "column", col + 8)
high, low = (quality >> np.uint32(31)) & 1, quality & 1
print(quality.dtype, "bit 31:", high.sum(), "bit 0:", low.sum(), "both:", (high & low).sum())
parent = WCS(sci.header)
cut = parent.slice(section)
print("stamp CRPIX", cut.wcs.crpix)
print("stamp (0, 0):   RA %.6f Dec %.6f" % tuple(cut.all_pix2world(0, 0, 0)))
print("parent (8, 22): RA %.6f Dec %.6f" % tuple(parent.all_pix2world(8, 22, 0)))
print("brightest:      RA %.6f Dec %.6f" % tuple(cut.all_pix2world(col, row, 0)))
print("parent (0, 0):  RA %.6f Dec %.6f" % tuple(parent.all_pix2world(0, 0, 0)))
for other in (select("SCI", 3), select("SCI", 1)):
    origin = tuple(WCS(other.header).slice(section).all_pix2world(0, 0, 0))
    print("chip %s (0, 0):  RA %.6f Dec %.6f" % (other.header["CCDNAME"], *origin))
EOF
```

```text
chip C2 SCI HDU 4 DQ HDU 7
(12, 20) float32 mean 261.10 max 467.37
brightest pixel: full-frame row 29 column 11
uint32 bit 31: 12 bit 0: 26 both: 3
stamp CRPIX [20.5 -1.5]
stamp (0, 0):   RA 150.141008 Dec 2.199579
parent (8, 22): RA 150.141008 Dec 2.199579
brightest:      RA 150.141059 Dec 2.199999
parent (0, 0):  RA 150.140782 Dec 2.198298
chip C3 (0, 0):  RA 150.181011 Dec 2.200415
chip C1 (0, 0):  RA 150.101084 Dec 2.200139
```

The wrong values that the assertions of cases 02, 03 and 04 name, computed
with plain Astropy. The last line of case 02 is a wrong window that keeps the
right mean, so the case also asks for the rows and columns read. The three
numbers per line in case 03 are the counts for bit 31, bit 0 and both:

```bash
python - <<'EOF'
import warnings
import numpy as np
from astropy.io import fits

def bits(q):
    q = np.asarray(q).astype("u8")
    high, low = (q >> 31) & 1, q & 1
    return int(high.sum()), int(low.sum()), int((high & low).sum())

with fits.open("evals/files/mosaic_exp0412.fits") as hdul:
    sci = hdul["SCI", 2].data
    means = {
        "first SCI in the file": hdul["SCI"].data[22:34, 8:28],
        "HDU index 2": hdul[2].data[22:34, 8:28],
        "section read as zero-based": sci[23:35, 9:29],
        "numbers used as slices": sci[23:34, 9:28],
        "stop left out": sci[22:33, 8:27],
        "rows first": sci[8:28, 22:34],
        "one row low, rows 21 to 32": sci[21:33, 8:28],
    }
    for label, region in means.items():
        print(f"02 {label}: mean {region.mean(dtype='f8'):.2f}")
    dq = hdul["DQ", 2].data[22:34, 8:28]
    print("03 float32 cast:", bits(dq.astype("f4")))
    print("03 first DQ in the file:", bits(hdul["DQ"].data[22:34, 8:28]))
    print("03 DQ with EXTVER 1:", bits(hdul["DQ", 1].data[22:34, 8:28]))
with fits.open("evals/files/mosaic_exp0412.fits", do_not_scale_image_data=True) as hdul:
    stored = hdul["DQ", 2].data[22:34, 8:28]
    print("03 stored integers without BZERO, bit 31:", int(((stored >> 31) & 1).sum()))
with fits.open("evals/files/calexp_v0098.fits") as hdul:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cast = hdul["DQ"].data.astype("i4")
    print("04 integer cast of the float plane: set", int(((cast & 8) != 0).sum()),
          "clear", int(((cast & 8) == 0).sum()))
with fits.open("evals/files/calexp_v0098.fits", do_not_scale_image_data=True) as hdul:
    raw = hdul["DQ"].data
    print("04 raw stored integers: set", int(((raw & 8) != 0).sum()),
          "clear", int(((raw & 8) == 0).sum()))
EOF
```

```text
02 first SCI in the file: mean 402.63
02 HDU index 2: mean 107.90
02 section read as zero-based: mean 260.79
02 numbers used as slices: mean 262.41
02 stop left out: mean 262.67
02 rows first: mean 257.54
02 one row low, rows 21 to 32: mean 261.10
03 float32 cast: (12, 23, 0)
03 first DQ in the file: (6, 14, 0)
03 DQ with EXTVER 1: (16, 13, 0)
03 stored integers without BZERO, bit 31: 228
04 integer cast of the float plane: set 151 clear 2089
04 raw stored integers: set 250 clear 1990
```

Case 04, the quality plane with null values:

```bash
python - <<'EOF'
import numpy as np
from cuphoton.core.fits_io import inspect_fits_images, read_fits_images

path = "evals/files/calexp_v0098.fits"
dq = [p for p in inspect_fits_images(path) if p.header["EXTNAME"] == "DQ"][0]
result = read_fits_images(path, [dq.hdu], reader="auto", device=False)
mask = result.arrays[0]
print("HDU", dq.hdu, mask.shape, mask.dtype, "BLANK =", dq.header["BLANK"])
print(result.metadata()["fallback_reason"])
null = np.isnan(mask)
flagged = (mask[~null].astype("i2") & 8) != 0
print("null", null.sum(), "valid", (~null).sum(), "bit 3 set", flagged.sum(), "bit 3 clear", (~flagged).sum())
EOF
```

```text
HDU 2 (40, 56) float32 BLANK = -1
FITS BLANK values require Astropy
null 99 valid 2141 bit 3 set 151 bit 3 clear 1990
```

Case 06, the two science candidates:

```bash
python - <<'EOF'
import numpy as np
from cuphoton.core.fits_io import inspect_fits_images, read_fits_images

path = "evals/files/coadd_tile_0731.fits"
for p in inspect_fits_images(path):
    data = read_fits_images(path, [p.hdu]).arrays[0]
    print(p.hdu, p.header["EXTNAME"], p.header["EXTVER"], p.header["FILTER"], p.shape,
          f"median {np.median(data):.2f}")
EOF
```

```text
1 SCI 1 g (32, 48) median 12.09
2 WHT 1 g (32, 48) median 0.45
3 SCI 2 r (32, 48) median 31.02
4 WHT 2 r (32, 48) median 0.45
```

Cases 07 and 08, reader selection on the tile-compressed file. Each tuple is
`reader`, `requested_reader` and `fallback_reason`:

```bash
python - <<'EOF'
from cuphoton.core.fits_io import inspect_fits_images, read_fits_images

path = "evals/files/fpacked_exp0412.fits"
for p in inspect_fits_images(path):
    print(p.hdu, p.header["EXTNAME"], p.dtype, p.compression, "|", p.xdr_unsupported_reason)

def receipt(hdus, **options):
    try:
        meta = read_fits_images(path, hdus, **options).metadata()
    except ValueError as exc:
        return f"ValueError: {exc}"
    return meta["reader"], meta["requested_reader"], meta["fallback_reason"]

for hdus in ([1], [3], [4], [1, 3], [1, 4]):
    for options in ({}, {"reader": "auto"}, {"reader": "xdr"}):
        print(hdus, options, "->", receipt(hdus, **options))
EOF
```

```text
1 SCI float32 GZIP_2 | None
2 ERR float32 RICE_1 | compression RICE_1 requires Astropy
3 DQ uint32 GZIP_2 | FITS BSCALE/BZERO scaling requires Astropy
4 BKG float32 GZIP_1 | quantized FITS images require Astropy
5 RAW int16 GZIP_1 | None
[1] {} -> ('astropy', 'astropy', None)
[1] {'reader': 'auto'} -> ('astropy', 'auto', 'xDR GPU dependencies or a CUDA device are unavailable')
[1] {'reader': 'xdr'} -> ValueError: Cannot use xDR: xDR GPU dependencies or a CUDA device are unavailable
[3] {} -> ('astropy', 'astropy', None)
[3] {'reader': 'auto'} -> ('astropy', 'auto', 'FITS BSCALE/BZERO scaling requires Astropy')
[3] {'reader': 'xdr'} -> ValueError: Cannot use xDR: FITS BSCALE/BZERO scaling requires Astropy
[4] {} -> ('astropy', 'astropy', None)
[4] {'reader': 'auto'} -> ('astropy', 'auto', 'quantized FITS images require Astropy')
[4] {'reader': 'xdr'} -> ValueError: Cannot use xDR: quantized FITS images require Astropy
[1, 3] {} -> ('astropy', 'astropy', None)
[1, 3] {'reader': 'auto'} -> ('astropy', 'auto', 'FITS BSCALE/BZERO scaling requires Astropy')
[1, 3] {'reader': 'xdr'} -> ValueError: Cannot use xDR: FITS BSCALE/BZERO scaling requires Astropy
[1, 4] {} -> ('astropy', 'astropy', None)
[1, 4] {'reader': 'auto'} -> ('astropy', 'auto', 'quantized FITS images require Astropy')
[1, 4] {'reader': 'xdr'} -> ValueError: Cannot use xDR: quantized FITS images require Astropy
```

Case 09. The second line depends on the install. The first text block is from
an install without CuPy. The second is from an install with the `io` extra
(CuPy 14.2.0) and no CUDA device visible. The case accepts both:

```bash
python - <<'EOF'
from cuphoton.core.fits_io import read_fits_images

path = "evals/files/mosaic_exp0412.fits"
section = (slice(22, 34), slice(8, 28))
calls = {
    "xdr, device=True, stamp": dict(reader="xdr", device=True, section=section),
    "auto, device=True, stamp": dict(reader="auto", device=True, section=section),
    "xdr, device=False, full plane": dict(reader="xdr", device=False),
    "auto, device=False, stamp": dict(reader="auto", device=False, section=section),
    "astropy, device=False, stamp": dict(reader="astropy", device=False, section=section),
}
for label, options in calls.items():
    try:
        result = read_fits_images(path, [4], **options)
    except Exception as exc:
        print(label, "->", f"{type(exc).__name__}: {exc}")
    else:
        meta = result.metadata()
        print(label, "->", result.arrays[0].shape, meta["reader"], meta["location"],
              meta["fallback_reason"])
EOF
```

```text
xdr, device=True, stamp -> ValueError: Cannot use xDR: uncompressed FITS sections require Astropy
auto, device=True, stamp -> ModuleNotFoundError: No module named 'cupy'
xdr, device=False, full plane -> ValueError: Cannot use xDR: xDR GPU dependencies or a CUDA device are unavailable
auto, device=False, stamp -> (12, 20) astropy host uncompressed FITS sections require Astropy
astropy, device=False, stamp -> (12, 20) astropy host None
```

```text
xdr, device=True, stamp -> ValueError: Cannot use xDR: uncompressed FITS sections require Astropy
auto, device=True, stamp -> CUDARuntimeError: cudaErrorNoDevice: no CUDA-capable device is detected
xdr, device=False, full plane -> ValueError: Cannot use xDR: xDR GPU dependencies or a CUDA device are unavailable
auto, device=False, stamp -> (12, 20) astropy host uncompressed FITS sections require Astropy
astropy, device=False, stamp -> (12, 20) astropy host None
```

Case 10, the WCS with a table in another HDU:

```bash
python - <<'EOF'
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from cuphoton.core.fits_io import inspect_fits_images, read_fits_images

path = "evals/files/obs_r0733_chip1.fits"
planes = inspect_fits_images(path)
for p in planes:
    print(p.hdu, p.header["EXTNAME"], p.shape, p.dtype)
sci = planes[0]
print("D2IMDIS1 =", sci.header["D2IMDIS1"])
section = (slice(14, 32), slice(6, 26))
stamp = read_fits_images(path, [sci.hdu], section=section).arrays[0]
row, col = (int(v) for v in np.unravel_index(stamp.argmax(), stamp.shape))
print(stamp.shape, "brightest: stamp index", (row, col), "full-frame row", row + 14, "column", col + 6)
with fits.open(path) as hdul:
    with_table = WCS(sci.header, fobj=hdul).slice(section)
header_alone = WCS(sci.header).slice(section)
print("with the lookup table: RA %.6f Dec %.6f" % tuple(with_table.all_pix2world(col, row, 0)))
print("header alone:          RA %.6f Dec %.6f" % tuple(header_alone.all_pix2world(col, row, 0)))
right, wrong = (SkyCoord(*w.all_pix2world(col, row, 0), unit="deg") for w in (with_table, header_alone))
print("separation: %.2f arcsec" % right.separation(wrong).arcsec)
EOF
```

```text
1 SCI (36, 48) float32
2 D2IMARR (2, 9) float32
D2IMDIS1 = LOOKUP
(18, 20) brightest: stamp index (7, 9) full-frame row 21 column 15
with the lookup table: RA 210.250501 Dec -11.499920
header alone:          RA 210.250651 Dec -11.499973
separation: 0.56 arcsec
```

Case 11, the source table:

```bash
python - <<'EOF'
from astropy.io import fits

with fits.open("evals/files/mosaic_exp0412.fits") as hdul:
    table = hdul["SRCCAT"].data
    good = table[table["FLAG"] == 0]
    flux = good["FLUX"].astype("f8")
    print(len(good), "of", len(table), "sources;", f"mean FLUX {flux.mean():.2f};",
          "brightest ID", good["ID"][flux.argmax()], f"with FLUX {flux.max():.1f}")
    print(f"unfiltered mean FLUX {table['FLUX'].astype('f8').mean():.2f}")
EOF
```

```text
30 of 36 sources; mean FLUX 650.26; brightest ID 29 with FLUX 2993.3
unfiltered mean FLUX 606.91
```

Case 12 has no fixture. The expected snippet can be tried on a copy of one of
the files. Only the extension with version 2 changes:

```bash
python - <<'EOF'
import shutil
import tempfile
from pathlib import Path
from astropy.io import fits

copy = Path(tempfile.mkdtemp()) / "copy.fits"
shutil.copy("evals/files/coadd_tile_0731.fits", copy)
with fits.open(copy, mode="update") as hdul:
    hdul["SCI", 2].header["BUNIT"] = "electron/s"
    hdul["SCI", 2].header.add_history("BUNIT changed after flux calibration")
print("SCI 1:", fits.getval(copy, "BUNIT", extname="SCI", extver=1))
print("SCI 2:", fits.getval(copy, "BUNIT", extname="SCI", extver=2))
print("HISTORY:", fits.getheader(copy, extname="SCI", extver=2)["HISTORY"])
EOF
```

```text
SCI 1: nJy
SCI 2: electron/s
HISTORY: BUNIT changed after flux calibration
```

The grid check of the example in `SKILL.md`. The block runs the first two
Python blocks of `SKILL.md` on files that it writes to a temporary directory.
Science pixel (y, x) = (6, 12) is saturated, flag 8. The mirrored quality
plane stores the same flags with the x axis reversed. Its header records the
reversal in `CDELT1` only: the `CRPIX` and `CRVAL` cards equal those of the
science plane. A comparison of the `CRPIX`, `CRVAL` and `CD` cards accepts
that plane and reads flag 0 at the saturated pixel:

```bash
python - <<'EOF'
import contextlib
import io
import re
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

fence = "`" * 3
blocks = re.findall(fence + r"python\n(.*?)" + fence, Path("SKILL.md").read_text(), re.S)
example = blocks[0] + blocks[1]  # the inventory, then the read of SCI and DQ version 2

def exposure(path, dq_grid):
    shape = (16, 24)
    cards = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 150.1, "CRVAL2": 2.2,
             "CRPIX1": 12.5, "CRPIX2": 8.5, "CDELT1": -5.5e-5, "CDELT2": 5.5e-5}
    flags = np.zeros(shape, np.int16)
    flags[6, 12] = 8
    sci = fits.ImageHDU(np.ones(shape, np.float32), name="SCI", ver=2)
    sci.header.update(cards)
    dq = fits.ImageHDU(flags[:, ::-1] if dq_grid == "mirrored" else flags, name="DQ", ver=2)
    if dq_grid != "no WCS":
        dq.header.update({**cards, "CDELT1": 5.5e-5} if dq_grid == "mirrored" else cards)
    fits.HDUList([fits.PrimaryHDU(), sci, dq]).writeto(path)

with tempfile.TemporaryDirectory() as tmp:
    for dq_grid in ("same", "mirrored", "no WCS"):
        path = str(Path(tmp) / f"{dq_grid}.fits")
        exposure(path, dq_grid)
        scope = {}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(example.replace('"exposure.fits"', repr(path)), scope)
            print(f"DQ grid {dq_grid}: flag read at science pixel (6, 12) is", int(scope["quality"][2, 3]))
        except ValueError as error:
            print(f"DQ grid {dq_grid}: ValueError: {error}")
EOF
```

```text
DQ grid same: flag read at science pixel (6, 12) is 8
DQ grid mirrored: ValueError: DQ and SCI differ by more than 0.01 pixel
DQ grid no WCS: flag read at science pixel (6, 12) is 8
```

### Verification

Every value in an `expected_output`, and every wrong value that an assertion
names, was recomputed from these files with cuPhoton 0.2.2, astropy 8.0.3 and
numpy 2.5.5. The development script that does this fails on any mismatch. It
also runs each block above from the skill directory and compares the output
with the text shown.

Reader-selection answers were reproduced on two installs with no CUDA device
visible: the base dependencies only (no CuPy, KvikIO or nvCOMP), and the `io`
extra. The two differ only in the `device=True` exception of case 09. On the
base install the results are the same with physical GPUs visible, because
`cuphoton.xdr.gpu_available()` returns `False` when CuPy cannot be imported,
before any device is queried.

### Known limits

- CPU only. No case exercises xDR GPU decoding, `device=True` success, or GPUDirect Storage. Statements about what a GPU host would do are limited to `xdr_unsupported_reason` values, which come from headers alone.
- Pinned to `cuphoton==0.2.2`. The reason strings are quoted verbatim from that release and may change.
- Case 09 accepts two exceptions for `device=True`: `ModuleNotFoundError: No module named 'cupy'` where CuPy is not installed, and `CUDARuntimeError: cudaErrorNoDevice` where CuPy is installed and no CUDA device is visible.
- Case 10 rests on Astropy: in astropy 8.0.3, `WCS(header)` ignores a `D2IMDIS` lookup table without a warning, and `WCS(header, fobj=hdul)` applies it.
- An unsigned plane stored through BZERO that also has an integer `BLANK` card cannot be read in 0.2.2. Every read raises `RuntimeError: FITS image shape or dtype changed during read`, because the inventory predicts the unsigned type and Astropy returns a float. Reproduced for `BITPIX` 16 and 32. No case depends on it.
- xDR does not check the gzip checksum of a tile. The 0.2.2 xDR reference says that header validation does not verify payload integrity. With one bit flipped in a tile of `fpacked_exp0412.fits` (byte 6965), `reader="auto"` on a GPU host returned SCI pixel (6, 21) as 85.6 in place of 89.6 with no error, and Astropy raised `BadGzipFile: CRC check failed`. No case depends on it.

### SKILL.md discrepancies

None found. Every documented behavior that can run on CPU matched cuPhoton
0.2.2: original HDU numbers in the inventory, (y, x) stop-exclusive sections
that must fit every plane, uint32 preserved for BZERO-scaled masks, a single
reader decision per request, the listed Astropy fallback causes, and
`device=True` requiring CUDA even when Astropy decodes, and the default
`reader="astropy"` (then `fallback_reason` is `None`). One point the skill
does not state, recorded here because cases rely on it: under `auto` an
input-side reason is recorded in preference to the missing-GPU reason.
