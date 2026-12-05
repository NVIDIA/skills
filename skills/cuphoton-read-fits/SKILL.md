---
name: cuphoton-read-fits
description: Inspect astronomical FITS image extensions, read selected planes or pixel cutouts with cuPhoton, and diagnose Astropy versus xDR reader selection.
license: Apache-2.0
metadata:
  author: NVIDIA <agent-skills@nvidia.com>
  tags:
    - cuphoton
    - fits
    - astronomy
    - image-io
    - xdr
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Read a FITS image with cuPhoton

## Identify the image extensions

Use the header inventory before reading pixels. cuPhoton lists nonempty 2-D
images and preserves their original HDU numbers even when it skips tables,
cubes, or an empty primary HDU.

```python
from cuphoton.core.fits_io import inspect_fits_images

path = "exposure.fits"
planes = inspect_fits_images(path)
for p in planes:
    print(p.hdu, p.header.get("EXTNAME"), p.header.get("EXTVER"),
          p.shape, p.dtype, p.header.get("BUNIT"), p.compression,
          p.xdr_unsupported_reason)
```

Identify the science extension and any associated quality or variance plane
from the file's conventions. Check the extension version, detector, and grid
when names repeat. If the requested product is a cube or a table, inspect
its axes or columns with Astropy. If multiple images still fit the request,
show the candidates and ask which one to use.

## Read the requested pixels

For example, after identifying `SCI` and `DQ` version 2 on the same pixel
grid, read rows 4–11 and columns 9–20. Adapt the selectors and bounds to the
inventory. A section uses zero-based, stop-exclusive, unit-step slices in
`(y, x)` order and must fit every selected plane. The example rejects a
quality plane whose shape differs from the science plane, or whose celestial
WCS puts the corners or the center of the science plane more than 0.01 pixel
away. Comparing header cards is not enough: two headers can describe
different grids with cards that the other one lacks. When either plane has
no celestial WCS, confirm from the instrument documentation that the two
share a pixel grid.

```python
import numpy as np
from astropy.wcs import WCS
from cuphoton.core.fits_io import read_fits_images

def select(name, version):
    matches = [p for p in planes if p.header.get("EXTNAME") == name
               and p.header.get("EXTVER", 1) == version]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} version {version}, found {len(matches)}")
    return matches[0]

sci, dq = select("SCI", 2), select("DQ", 2)
if dq.shape != sci.shape:
    raise ValueError("DQ and SCI have different shapes")
sci_wcs, dq_wcs = WCS(sci.header), WCS(dq.header)
if sci_wcs.has_celestial and dq_wcs.has_celestial:
    ny, nx = sci.shape
    x = np.array([0, nx - 1, 0, nx - 1, (nx - 1) / 2])
    y = np.array([0, 0, ny - 1, ny - 1, (ny - 1) / 2])
    sky = sci_wcs.celestial.pixel_to_world(x, y)
    qx, qy = dq_wcs.celestial.world_to_pixel(sky)
    if not np.all(np.hypot(qx - x, qy - y) <= 0.01):
        raise ValueError("DQ and SCI differ by more than 0.01 pixel")
section = (slice(4, 12), slice(9, 21))
result = read_fits_images(path, [sci.hdu, dq.hdu], section=section,
                          reader="auto", device=False)
image, quality = result.arrays
print(result.metadata())
```

Request just the science HDU when that is all the user needs. Omit
`section` only for a full-plane read. Before interpreting bits, check
`quality.dtype.kind in "biu"` and use the instrument's flag definitions.
If scaling or null handling produced floating-point quality values, inspect
the encoding before casting or masking. For a standalone 2-D
WCS in the science header, `WCS(sci.header).slice(section)` from
`astropy.wcs` shifts the pixel origin for the cutout. Check that its pixel
`(0, 0)` maps to the same sky position as the parent pixel `(9, 4)` here.
WCS solutions that reference other HDUs also need those distortion tables.

## Explain which reader ran

Report the selected HDUs, section, output shapes and dtypes. Read `reader`,
`location`, and `fallback_reason` from `result.metadata()`. Without a
`reader` argument the call uses Astropy and records no fallback. Pass
`reader="auto"` or `"xdr"` to request xDR. The reader
decision covers the entire request. An uncompressed cutout, FITS scaling or
integer `BLANK` values, unsupported compression, or missing GPU prerequisites
can select Astropy for all planes under `auto`. Use the recorded reason.
If one extension changes the reader for the whole request, read the
candidate HDUs separately with the same section and compare their receipts.
For eligible inputs, `reader="xdr"` requires GPU decoding. A failure after
decoding starts propagates to the caller. xDR does not check the gzip
checksum of a compressed tile. A damaged tile can decode to wrong pixels
without an error, while Astropy raises on it. Use `reader="astropy"` when
file integrity is in doubt.

`device=False` returns NumPy arrays even after xDR decoding.
`device=True` returns CuPy arrays and requires a usable CUDA environment
even when Astropy decoded the pixels. Establishing native GPUDirect Storage
use needs separate storage-route evidence.

See the [cuPhoton 0.2.2 FITS reader guide](https://github.com/NVIDIA/cuPhoton/blob/v0.2.2/docs/guide/read-fits.qmd)
for the supported tile-compression and section-read combinations.
