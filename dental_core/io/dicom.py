import hashlib
import io
import os
from typing import Optional, Tuple, Union, List
import numpy as np
import cv2

from ..schemas.panorama_contract import PanoramaImageMeta


PHI_ATTRIBUTES: List[str] = [
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientSex",
    "PatientAge",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "InstitutionName",
    "InstitutionAddress",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
    "AccessionNumber",
    "StudyID",
]


def apply_windowing(
    image: np.ndarray,
    window_center: float,
    window_width: float,
) -> np.ndarray:
    """
    Applies radiological windowing (level/width) to convert a 16-bit/float medical image
    into an 8-bit unsigned integer grayscale array [0, 255].
    """
    if window_width <= 0:
        raise ValueError("window_width must be strictly positive.")

    img_float = image.astype(np.float32)
    lower = window_center - (window_width / 2.0)
    upper = window_center + (window_width / 2.0)

    windowed = np.clip(img_float, lower, upper)
    normalized = ((windowed - lower) / window_width) * 255.0
    return np.round(normalized).astype(np.uint8)


def strip_phi_tags(dicom_dataset):
    """
    Anonymizes Protected Health Information (PHI) fields on a pydicom Dataset
    or dictionary-like metadata object in place and returns it.
    """
    if dicom_dataset is None:
        return None

    if isinstance(dicom_dataset, dict):
        for attr in PHI_ATTRIBUTES:
            if attr in dicom_dataset:
                dicom_dataset[attr] = "ANONYMIZED"
        return dicom_dataset

    for attr in PHI_ATTRIBUTES:
        if hasattr(dicom_dataset, attr):
            try:
                setattr(dicom_dataset, attr, "ANONYMIZED")
            except Exception:
                pass

    if hasattr(dicom_dataset, "remove_private_tags"):
        try:
            dicom_dataset.remove_private_tags()
        except Exception:
            pass

    return dicom_dataset


def extract_dicom_pixel_spacing(dicom_dataset) -> Optional[Tuple[float, float]]:
    """
    Extract physical pixel spacing (row_mm, col_mm) from a DICOM dataset.
    Checks ImagerPixelSpacing (0018,1164) and PixelSpacing (0028,0030).
    Returns None if neither is present or valid.
    """
    if dicom_dataset is None:
        return None
    for attr in ("ImagerPixelSpacing", "PixelSpacing"):
        val = dicom_dataset.get(attr) if isinstance(dicom_dataset, dict) else getattr(dicom_dataset, attr, None)
        if val is not None:
            try:
                if hasattr(val, "__len__") and len(val) >= 2:
                    r_mm, c_mm = float(val[0]), float(val[1])
                    if r_mm > 0 and c_mm > 0:
                        return (round(r_mm, 6), round(c_mm, 6))
            except (TypeError, ValueError):
                continue
    return None


def load_medical_image(
    path: Union[str, os.PathLike],
    window_center: Optional[float] = None,
    window_width: Optional[float] = None,
    anonymize: bool = True,
) -> np.ndarray:
    """
    Loads a medical radiograph from a DICOM (.dcm/.dicom) or standard image file (.png/.jpg/.tif).
    Applies optional 16-bit windowing if window_center and window_width are provided,
    or normalizes high-bit-depth arrays to 8-bit uint8.
    """
    path_str = str(path)
    if not os.path.exists(path_str):
        raise FileNotFoundError(f"Medical image file not found: {path_str}")

    ext = os.path.splitext(path_str)[1].lower()
    if ext in (".dcm", ".dicom"):
        try:
            import pydicom
        except ImportError as exc:
            raise ImportError(
                "pydicom is required to load DICOM files. Install with `pip install pydicom`."
            ) from exc

        ds = pydicom.dcmread(path_str)
        if anonymize:
            strip_phi_tags(ds)

        pixel_array = ds.pixel_array.astype(np.float32)

        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        pixel_array = pixel_array * slope + intercept

        wc = window_center
        ww = window_width
        if wc is None and hasattr(ds, "WindowCenter"):
            raw_wc = ds.WindowCenter
            wc = float(raw_wc[0]) if isinstance(raw_wc, (list, tuple)) or hasattr(raw_wc, "__iter__") else float(raw_wc)
        if ww is None and hasattr(ds, "WindowWidth"):
            raw_ww = ds.WindowWidth
            ww = float(raw_ww[0]) if isinstance(raw_ww, (list, tuple)) or hasattr(raw_ww, "__iter__") else float(raw_ww)

        if wc is not None and ww is not None and ww > 0:
            img_8bit = apply_windowing(pixel_array, wc, ww)
        else:
            p_min = float(np.min(pixel_array))
            p_max = float(np.max(pixel_array))
            if p_max > p_min:
                img_8bit = np.round(((pixel_array - p_min) / (p_max - p_min)) * 255.0).astype(np.uint8)
            else:
                img_8bit = np.zeros_like(pixel_array, dtype=np.uint8)

        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            img_8bit = 255 - img_8bit

        return img_8bit

    raw = cv2.imread(path_str, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Failed to decode image file: {path_str}")

    if raw.dtype == np.uint16 or raw.dtype == np.int16 or raw.dtype == np.float32:
        if window_center is not None and window_width is not None:
            return apply_windowing(raw, window_center, window_width)
        r_min = float(np.min(raw))
        r_max = float(np.max(raw))
        if r_max > r_min:
            return np.round(((raw.astype(np.float32) - r_min) / (r_max - r_min)) * 255.0).astype(np.uint8)
        return np.zeros_like(raw, dtype=np.uint8)

    if window_center is not None and window_width is not None:
        return apply_windowing(raw, window_center, window_width)

    return raw


def _ensure_bgr_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr


def load_panorama_normalized(
    source: Union[str, os.PathLike, bytes],
    filename: Optional[str] = None,
    window_center: Optional[float] = None,
    window_width: Optional[float] = None,
    anonymize: bool = True,
) -> Tuple[np.ndarray, PanoramaImageMeta]:
    """
    Canonical panorama loader returning (bgr_uint8_3ch_image, PanoramaImageMeta).
    Supports DICOM (.dcm/.dicom or DICM preamble bytes) and PNG/JPEG/TIFF from path or bytes.
    """
    if isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        eff_name = filename or "uploaded_panorama"
    else:
        path_str = str(source)
        if not os.path.exists(path_str):
            raise FileNotFoundError(f"Panorama image file not found: {path_str}")
        eff_name = filename or os.path.basename(path_str)
        with open(path_str, "rb") as f:
            raw_bytes = f.read()

    if len(raw_bytes) == 0:
        raise ValueError("Panorama payload is empty.")

    sha256_hash = hashlib.sha256(raw_bytes).hexdigest()
    ext = os.path.splitext(eff_name)[1].lower()
    is_dicom = ext in (".dcm", ".dicom") or (len(raw_bytes) >= 132 and raw_bytes[128:132] == b"DICM")

    if is_dicom:
        try:
            import pydicom
        except ImportError as exc:
            raise ImportError("pydicom is required to decode DICOM panorama bytes.") from exc

        ds = pydicom.dcmread(io.BytesIO(raw_bytes), force=True)
        spacing = extract_dicom_pixel_spacing(ds)
        if anonymize:
            strip_phi_tags(ds)

        pixel_array = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        pixel_array = pixel_array * slope + intercept

        wc = window_center
        ww = window_width
        if wc is None and hasattr(ds, "WindowCenter"):
            raw_wc = ds.WindowCenter
            wc = float(raw_wc[0]) if isinstance(raw_wc, (list, tuple)) or hasattr(raw_wc, "__iter__") else float(raw_wc)
        if ww is None and hasattr(ds, "WindowWidth"):
            raw_ww = ds.WindowWidth
            ww = float(raw_ww[0]) if isinstance(raw_ww, (list, tuple)) or hasattr(raw_ww, "__iter__") else float(raw_ww)

        if wc is not None and ww is not None and ww > 0:
            img_8bit = apply_windowing(pixel_array, wc, ww)
        else:
            p_min, p_max = float(np.min(pixel_array)), float(np.max(pixel_array))
            if p_max > p_min:
                img_8bit = np.round(((pixel_array - p_min) / (p_max - p_min)) * 255.0).astype(np.uint8)
            else:
                img_8bit = np.zeros_like(pixel_array, dtype=np.uint8)

        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            img_8bit = 255 - img_8bit

        bgr_u8 = _ensure_bgr_uint8(img_8bit)
        h, w = bgr_u8.shape[:2]
        meta = PanoramaImageMeta(
            filename=eff_name,
            width=int(w),
            height=int(h),
            sha256_hash=sha256_hash,
            source_format="DICOM",
            pixel_spacing_mm=spacing,
            is_calibrated=spacing is not None,
        )
        return bgr_u8, meta

    np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(np_buf, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError(f"Failed to decode panorama image: {eff_name}")

    if decoded.dtype in (np.uint16, np.int16, np.float32, np.float64):
        if window_center is not None and window_width is not None:
            decoded_u8 = apply_windowing(decoded, window_center, window_width)
        else:
            r_min, r_max = float(np.min(decoded)), float(np.max(decoded))
            if r_max > r_min:
                decoded_u8 = np.round(((decoded.astype(np.float32) - r_min) / (r_max - r_min)) * 255.0).astype(np.uint8)
            else:
                decoded_u8 = np.zeros_like(decoded, dtype=np.uint8)
    else:
        decoded_u8 = decoded.astype(np.uint8)

    bgr_u8 = _ensure_bgr_uint8(decoded_u8)
    h, w = bgr_u8.shape[:2]
    fmt = "JPEG" if ext in (".jpg", ".jpeg") else ("TIFF" if ext in (".tif", ".tiff") else "PNG")
    meta = PanoramaImageMeta(
        filename=eff_name,
        width=int(w),
        height=int(h),
        sha256_hash=sha256_hash,
        source_format=fmt,
        pixel_spacing_mm=None,
        is_calibrated=False,
    )
    return bgr_u8, meta
