def load_fits(filepath):
    try:
        with fits.open(filepath, memmap=True, ignore_missing_end=True) as hdul:
            data, header = None, None
            for hdu in hdul:
                if hdu.data is not None and np.ndim(hdu.data) >= 2:
                    data   = np.array(hdu.data, dtype=np.float64)
                    header = hdu.header
                    break
            if data is None:
                return None, None
            if data.ndim == 3:
                data = data[np.argmax(data.mean(axis=(1, 2)))]
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            data = np.clip(data, 0, None)
            return data, header
    except Exception:
        return None, None


def parse_obs_date(header):
    """
    Extract observation datetime from FITS header.
    FIX: removed stray 'date_str' variable; now uses 'raw' correctly.
    """
    if header is None:
        return None


    for key in ('DATE-OBS', 'DATE_OBS', 'DATE-BEG', 'DATE', 'T_OBS', 'DATE-END'):
        if key not in header:
            continue
        raw = str(header[key]).strip()

        # SUIT uses dots instead of colons in time: 2024-05-17T06.29.56.558
        raw = raw.replace('.', ':', 2) if 'T' in raw and raw.count('.') >= 2 else raw
        raw = raw[:19]   # truncate to YYYY-MM-DDTHH:MM:SS

        for fmt in ('%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S', '%Y-%m-%d'):
            try:
                return datetime.datetime.strptime(raw[:len(fmt)], fmt[:len(raw)])
            except ValueError:
                continue

    return None   # caller will fall back to filename


def parse_date_from_filename(fp):
    """
    Extract date (and optionally time) from ISRO filename patterns.
    SUIT:  ...2024-05-17T06.29.56...  → datetime

    VELC:  ...20240517_124222...       → datetime
    """
    import re
    name = os.path.basename(fp)

    # Pattern 1 — SUIT: 2024-05-17T06.29.56
    m = re.search(r'(\d{4}-\d{2}-\d{2})T(\d{2})\.(\d{2})\.(\d{2})', name)
    if m:
        date_part = m.group(1)
        time_part = f"{m.group(2)}:{m.group(3)}:{m.group(4)}"
        try:
            return datetime.datetime.strptime(f"{date_part}T{time_part}",
                                              '%Y-%m-%dT%H:%M:%S')
        except ValueError:
            pass

    # Pattern 2 — VELC: 20240517_124222
    m = re.search(r'(\d{8})_(\d{6})', name)
    if m:
        try:
            return datetime.datetime.strptime(m.group(1) + m.group(2),
                                              '%Y%m%d%H%M%S')
        except ValueError:
            pass

    # Pattern 3 — bare 8-digit date: 20240517

    m = re.search(r'(\d{8})', name)
    if m:
        try:
            return datetime.datetime.strptime(m.group(1), '%Y%m%d')
        except ValueError:
            pass

    return None


def normalize(data, lo_pct=1, hi_pct=99):
    pos = data[data > 0]
    if len(pos) == 0:
        return np.zeros_like(data)
    lo, hi = np.percentile(pos, [lo_pct, hi_pct])
    if hi == lo:
        return np.zeros_like(data)
    return np.clip((data - lo) / (hi - lo), 0, 1)


def get_plate_scale(header):
    """
    Return plate scale in arcsec/pixel.
    FIX: threshold changed to < 0.01 so that 0.698 arcsec/px

         is NOT mistakenly converted (it is already in arcsec).
         Only values like 0.000194° get multiplied by 3600.
    """
    if header is None:
        return 0.698          # SUIT nominal from your header
    for key in ('CDELT1', 'CD1_1', 'SECPIX', 'PLATESCL'):
        if key not in header:
            continue
        try:
            val = abs(float(header[key]))
        except (ValueError, TypeError):
            continue
        if val == 0:
            continue
        # Only convert if clearly in degrees (sub-arcminute value < 0.01)
        if key in ('CDELT1', 'CD1_1') and val < 0.01:
            val *= 3600.0    # degrees → arcsec
        return val
    return 0.698


def safe_header_str(header, *keys, default='UNK'):
    """Read header key; skip 'NA' string and missing keys."""
    if header is None:

        return default
    for k in keys:
        v = header.get(k, None)
        if v is not None and str(v).strip().upper() not in ('NA', 'N/A', '', 'NONE'):
            return str(v).strip()
    return default


def safe_header_float(header, *keys, default=0.0):
    """Read numeric header key; skip 'NA' strings."""
    if header is None:
        return default
    for k in keys:
        v = header.get(k, None)
        if v is not None:
            try:
                f = float(v)
                if np.isfinite(f):
                    return f
            except (ValueError, TypeError):
                continue
    return default


def resize_for_display(img, target=512):
    if img is None:

        return np.zeros((target, target))
    return cv2.resize(img.astype(np.float32), (target, target),
                      interpolation=cv2.INTER_AREA).astype(np.float64)


def get_wcs_coords(header, x, y):
    try:
        wcs = WCS(header, naxis=2)
        world = wcs.pixel_to_world(x, y)
        return float(world.Tx.to('arcsec').value), float(world.Ty.to('arcsec').value)
    except Exception:
        ps = get_plate_scale(header)
        cx = header.get('CRPIX1', 352) if header else 352
        cy = header.get('CRPIX2', 352) if header else 352
        return (x - cx) * ps, (y - cy) * ps


print("  Block 3 (corrected) — all utility functions defined")
print(f"   parse_obs_date  : fixed (date_str → raw)")
print(f"   get_plate_scale : fixed (threshold 1.0 → 0.01)")
print(f"   parse_date_from_filename : handles SUIT T-dot and VELC underscore patterns")