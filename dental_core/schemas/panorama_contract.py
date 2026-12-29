from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
import uuid

import numpy as np

SCHEMA_VERSION = "dental_core.panorama_hitl.v1"

PERMANENT_FDI: Set[int] = {
    11, 12, 13, 14, 15, 16, 17, 18,
    21, 22, 23, 24, 25, 26, 27, 28,
    31, 32, 33, 34, 35, 36, 37, 38,
    41, 42, 43, 44, 45, 46, 47, 48,
}

DECIDUOUS_FDI: Set[int] = {
    51, 52, 53, 54, 55,
    61, 62, 63, 64, 65,
    71, 72, 73, 74, 75,
    81, 82, 83, 84, 85,
}

SUPERNUMERARY_FDI: Set[int] = {19, 29, 39, 49}

ALL_VALID_FDI: Set[int] = PERMANENT_FDI | DECIDUOUS_FDI | SUPERNUMERARY_FDI

DENTITION_CLASS_NAMES: Tuple[str, ...] = (
    "permanent_erupted",
    "deciduous",
    "tooth_germ",
)

DENTITION_CLASS_TO_ID: Dict[str, int] = {
    "permanent_erupted": 0,
    "deciduous": 1,
    "tooth_germ": 2,
}

PERMANENT_TO_DECIDUOUS_FDI: Dict[int, int] = {
    11: 51, 12: 52, 13: 53, 14: 54, 15: 55,
    21: 61, 22: 62, 23: 63, 24: 64, 25: 65,
    31: 71, 32: 72, 33: 73, 34: 74, 35: 75,
    41: 81, 42: 82, 43: 83, 44: 84, 45: 85,
}

DECIDUOUS_TO_PERMANENT_FDI: Dict[int, int] = {v: k for k, v in PERMANENT_TO_DECIDUOUS_FDI.items()}

RESTORATION_CATEGORIES: Tuple[str, ...] = (
    "Inlay/Onlay",
    "Crown/Bridge",
    "Implant",
    "Endodontic (RCT)",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_fdi_number(fdi: int, allow_unknown: bool = False) -> bool:
    """Validate ISO 3950 FDI tooth notation (permanent, deciduous, or quadrant+9 supernumerary)."""
    try:
        val = int(fdi)
    except (TypeError, ValueError):
        return False
    if allow_unknown and val == 0:
        return True
    return val in ALL_VALID_FDI


def bbox_xyxy_to_norm_xywh(
    bbox_xyxy: Sequence[float],
    width: int,
    height: int,
    precision: int = 6,
) -> Dict[str, float]:
    """Convert pixel [x1, y1, x2, y2] in original image coordinates to normalized {x, y, w, h} in [0, 1]."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({width}, {height}).")
    if len(bbox_xyxy) < 4:
        raise ValueError("bbox_xyxy must contain 4 elements [x1, y1, x2, y2].")
    x1, y1, x2, y2 = map(float, bbox_xyxy[:4])
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    nx = max(0.0, min(1.0, x1 / float(width)))
    ny = max(0.0, min(1.0, y1 / float(height)))
    nx2 = max(0.0, min(1.0, x2 / float(width)))
    ny2 = max(0.0, min(1.0, y2 / float(height)))
    return {
        "x": round(nx, precision),
        "y": round(ny, precision),
        "w": round(max(0.0, nx2 - nx), precision),
        "h": round(max(0.0, ny2 - ny), precision),
    }


def norm_xywh_to_bbox_xyxy(
    norm_box: Dict[str, float],
    width: int,
    height: int,
    precision: int = 2,
) -> List[float]:
    """Convert normalized {x, y, w, h} in [0, 1] back to pixel [x1, y1, x2, y2]."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({width}, {height}).")
    nx = float(norm_box.get("x", 0.0))
    ny = float(norm_box.get("y", 0.0))
    nw = float(norm_box.get("w", 0.0))
    nh = float(norm_box.get("h", 0.0))
    x1 = max(0.0, min(float(width), nx * float(width)))
    y1 = max(0.0, min(float(height), ny * float(height)))
    x2 = max(0.0, min(float(width), (nx + nw) * float(width)))
    y2 = max(0.0, min(float(height), (ny + nh) * float(height)))
    return [round(x1, precision), round(y1, precision), round(x2, precision), round(y2, precision)]


def polygon_px_to_norm(
    points_px: Sequence[Sequence[float]],
    width: int,
    height: int,
    precision: int = 6,
) -> List[Dict[str, float]]:
    """Convert pixel polygon [[x, y], ...] to normalized [{'x': nx, 'y': ny}, ...]."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({width}, {height}).")
    out: List[Dict[str, float]] = []
    for pt in points_px:
        px, py = float(pt[0]), float(pt[1])
        out.append(
            {
                "x": round(max(0.0, min(1.0, px / float(width))), precision),
                "y": round(max(0.0, min(1.0, py / float(height))), precision),
            }
        )
    return out


def polygon_norm_to_px(
    points_norm: Sequence[Union[Dict[str, float], Sequence[float]]],
    width: int,
    height: int,
    precision: int = 2,
) -> List[List[float]]:
    """Convert normalized polygon points back to pixel [[x, y], ...]."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({width}, {height}).")
    out: List[List[float]] = []
    for pt in points_norm:
        if isinstance(pt, dict):
            nx, ny = float(pt["x"]), float(pt["y"])
        else:
            nx, ny = float(pt[0]), float(pt[1])
        px = max(0.0, min(float(width), nx * float(width)))
        py = max(0.0, min(float(height), ny * float(height)))
        out.append([round(px, precision), round(py, precision)])
    return out


def compute_tooth_axis_and_apex(
    fdi: int,
    bbox_xyxy: Sequence[float],
    polygon_px: Optional[Sequence[Sequence[float]]] = None,
) -> Dict[str, Any]:
    """
    Compute the tooth's principal anatomical axis vector (crown -> root apex),
    inclination angle in degrees, crown center [x, y], and root apex anchor [x, y].
    Maxillary teeth (Q1/Q2/Q5/Q6 or 19/29) have apices superiorly (smaller Y);
    Mandibular teeth (Q3/Q4/Q7/Q8 or 39/49) have apices inferiorly (larger Y).
    """
    x1, y1, x2, y2 = map(float, bbox_xyxy[:4])
    quadrant = int(fdi) // 10 if fdi else 0
    is_maxillary = quadrant in (1, 2, 5, 6)

    if polygon_px is not None and len(polygon_px) >= 4:
        pts = np.asarray(polygon_px, dtype=np.float64)
        mean = pts.mean(axis=0)
        centered = pts - mean
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major_vec = eigvecs[:, int(np.argmax(eigvals))]
        # Orient vector from crown toward root apex
        if is_maxillary and major_vec[1] > 0:
            major_vec = -major_vec
        elif not is_maxillary and major_vec[1] < 0:
            major_vec = -major_vec
        proj = centered @ major_vec
        apex_pt = pts[int(np.argmax(proj))].tolist()
        crown_pt = pts[int(np.argmin(proj))].tolist()
    else:
        cx = 0.5 * (x1 + x2)
        if is_maxillary:
            major_vec = np.array([0.0, -1.0], dtype=np.float64)
            apex_pt = [cx, y1]
            crown_pt = [cx, y2]
        else:
            major_vec = np.array([0.0, 1.0], dtype=np.float64)
            apex_pt = [cx, y2]
            crown_pt = [cx, y1]

    norm = float(np.linalg.norm(major_vec)) or 1.0
    unit_vec = [round(float(major_vec[0] / norm), 6), round(float(major_vec[1] / norm), 6)]
    # Deviation from vertical (0 deg = strictly vertical)
    vertical_ref = np.array([0.0, -1.0 if is_maxillary else 1.0])
    cos_theta = float(np.clip(np.dot(unit_vec, vertical_ref), -1.0, 1.0))
    tilt_deg = round(math.degrees(math.acos(cos_theta)), 2)

    return {
        "is_maxillary": is_maxillary,
        "axis_unit_vec": unit_vec,
        "tilt_deg": tilt_deg,
        "apex_xy": [round(float(apex_pt[0]), 2), round(float(apex_pt[1]), 2)],
        "crown_xy": [round(float(crown_pt[0]), 2), round(float(crown_pt[1]), 2)],
    }


@dataclass
class PanoramaImageMeta:
    filename: str
    width: int
    height: int
    sha256_hash: str = ""
    source_format: str = "PNG"
    pixel_spacing_mm: Optional[Tuple[float, float]] = None  # (row_spacing_mm, col_spacing_mm)
    is_calibrated: bool = False
    midline_x: Optional[float] = None

    def validate(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid image dimensions: {self.width}x{self.height}")
        if self.pixel_spacing_mm is not None:
            r_mm, c_mm = self.pixel_spacing_mm
            if r_mm <= 0 or c_mm <= 0:
                raise ValueError(f"pixel_spacing_mm must be positive, got {self.pixel_spacing_mm}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "width": int(self.width),
            "height": int(self.height),
            "sha256_hash": self.sha256_hash,
            "source_format": self.source_format,
            "pixel_spacing_mm": list(self.pixel_spacing_mm) if self.pixel_spacing_mm else None,
            "is_calibrated": bool(self.is_calibrated and self.pixel_spacing_mm is not None),
            "midline_x": round(float(self.midline_x), 2) if self.midline_x is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PanoramaImageMeta":
        spacing_raw = data.get("pixel_spacing_mm")
        spacing = (
            (float(spacing_raw[0]), float(spacing_raw[1]))
            if isinstance(spacing_raw, (list, tuple)) and len(spacing_raw) == 2
            else None
        )
        obj = cls(
            filename=str(data.get("filename", "")),
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0)),
            sha256_hash=str(data.get("sha256_hash", "")),
            source_format=str(data.get("source_format", "PNG")),
            pixel_spacing_mm=spacing,
            is_calibrated=bool(data.get("is_calibrated", spacing is not None)),
            midline_x=float(data["midline_x"]) if data.get("midline_x") is not None else None,
        )
        obj.validate()
        return obj


@dataclass
class ToothAnnotation:
    fdi: int
    bbox_xyxy: List[float]
    polygon_px: List[List[float]] = field(default_factory=list)
    confidence: float = 1.0
    uncertain: bool = False
    is_supernumerary: bool = False
    restoration_tags: List[str] = field(default_factory=list)
    clinician_corrected: bool = False
    original_fdi: Optional[int] = None
    tooth_class: str = "permanent_erupted"
    tooth_class_id: int = 0
    is_tooth_germ: bool = False
    instance_id: str = field(default_factory=lambda: f"tooth-{uuid.uuid4().hex[:8]}")

    def validate(self, allow_unknown_fdi: bool = True) -> None:
        if not validate_fdi_number(self.fdi, allow_unknown=allow_unknown_fdi):
            raise ValueError(f"Invalid FDI tooth number: {self.fdi}")
        if self.tooth_class not in DENTITION_CLASS_TO_ID:
            raise ValueError(f"Unsupported tooth_class: {self.tooth_class}")
        if len(self.bbox_xyxy) != 4:
            raise ValueError(f"bbox_xyxy must have 4 coordinates, got {self.bbox_xyxy}")
        x1, y1, x2, y2 = map(float, self.bbox_xyxy)
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Invalid bbox_xyxy ordering: {self.bbox_xyxy}")

    def ensure_polygon(self) -> List[List[float]]:
        if self.polygon_px and len(self.polygon_px) >= 3:
            return self.polygon_px
        x1, y1, x2, y2 = map(float, self.bbox_xyxy)
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    def to_dict(self) -> Dict[str, Any]:
        cls_name = self.tooth_class if self.tooth_class in DENTITION_CLASS_TO_ID else "permanent_erupted"
        if int(self.fdi) in DECIDUOUS_FDI and cls_name == "permanent_erupted":
            cls_name = "deciduous"
        cls_id = DENTITION_CLASS_TO_ID[cls_name]
        return {
            "instance_id": self.instance_id,
            "fdi": int(self.fdi),
            "bbox_xyxy": [round(float(c), 2) for c in self.bbox_xyxy[:4]],
            "polygon_px": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in self.ensure_polygon()],
            "confidence": round(float(self.confidence), 4),
            "uncertain": bool(self.uncertain),
            "is_supernumerary": bool(self.is_supernumerary or int(self.fdi) in SUPERNUMERARY_FDI),
            "tooth_class": cls_name,
            "tooth_class_id": cls_id,
            "is_tooth_germ": bool(self.is_tooth_germ or cls_name == "tooth_germ"),
            "restoration_tags": list(dict.fromkeys(self.restoration_tags)),
            "clinician_corrected": bool(self.clinician_corrected),
            "original_fdi": int(self.original_fdi) if self.original_fdi is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToothAnnotation":
        fdi = int(data.get("fdi", 0))
        default_cls = "deciduous" if fdi in DECIDUOUS_FDI else "permanent_erupted"
        raw_cls = data.get("tooth_class")
        raw_cls_id = data.get("tooth_class_id")
        if raw_cls in DENTITION_CLASS_TO_ID:
            tooth_class = str(raw_cls)
        elif raw_cls_id is not None and 0 <= int(raw_cls_id) < len(DENTITION_CLASS_NAMES):
            tooth_class = DENTITION_CLASS_NAMES[int(raw_cls_id)]
        elif data.get("is_tooth_germ"):
            tooth_class = "tooth_germ"
        else:
            tooth_class = default_cls
        tooth_class_id = DENTITION_CLASS_TO_ID[tooth_class]
        obj = cls(
            instance_id=str(data.get("instance_id") or f"tooth-{uuid.uuid4().hex[:8]}"),
            fdi=fdi,
            bbox_xyxy=[float(x) for x in data["bbox_xyxy"][:4]],
            polygon_px=[[float(p[0]), float(p[1])] for p in data.get("polygon_px", [])],
            confidence=float(data.get("confidence", 1.0)),
            uncertain=bool(data.get("uncertain", False)),
            is_supernumerary=bool(data.get("is_supernumerary", fdi in SUPERNUMERARY_FDI)),
            restoration_tags=list(data.get("restoration_tags", [])),
            clinician_corrected=bool(data.get("clinician_corrected", False)),
            original_fdi=int(data["original_fdi"]) if data.get("original_fdi") is not None else None,
            tooth_class=tooth_class,
            tooth_class_id=tooth_class_id,
            is_tooth_germ=bool(data.get("is_tooth_germ", tooth_class == "tooth_germ")),
        )
        obj.validate(allow_unknown_fdi=True)
        return obj


@dataclass
class LesionAnnotation:
    category: str  # "caries" | "periapical" | "restoration"
    label: str
    bbox_xyxy: List[float]
    fdi: Optional[int] = None
    confidence: float = 1.0
    clinical_status: str = "DEFINITE"
    rct_associated: Optional[bool] = None
    lesion_subtype: Optional[str] = None
    isolated_anatomical_suspicion: Optional[bool] = None
    raw_class: Optional[str] = None
    clinician_corrected: bool = False
    instance_id: str = field(default_factory=lambda: f"lesion-{uuid.uuid4().hex[:8]}")

    def validate(self) -> None:
        if self.category not in ("caries", "periapical", "restoration"):
            raise ValueError(f"Unsupported lesion category: {self.category}")
        if len(self.bbox_xyxy) != 4:
            raise ValueError("Lesion bbox_xyxy must contain 4 coordinates.")
        if self.fdi is not None and not validate_fdi_number(self.fdi, allow_unknown=True):
            raise ValueError(f"Invalid lesion FDI reference: {self.fdi}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "category": self.category,
            "label": self.label,
            "bbox_xyxy": [round(float(c), 2) for c in self.bbox_xyxy[:4]],
            "fdi": int(self.fdi) if self.fdi is not None else None,
            "confidence": round(float(self.confidence), 4),
            "clinical_status": self.clinical_status,
            "rct_associated": self.rct_associated,
            "lesion_subtype": self.lesion_subtype,
            "isolated_anatomical_suspicion": self.isolated_anatomical_suspicion,
            "raw_class": self.raw_class,
            "clinician_corrected": bool(self.clinician_corrected),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LesionAnnotation":
        obj = cls(
            instance_id=str(data.get("instance_id") or f"lesion-{uuid.uuid4().hex[:8]}"),
            category=str(data["category"]),
            label=str(data.get("label", data["category"])),
            bbox_xyxy=[float(x) for x in data["bbox_xyxy"][:4]],
            fdi=int(data["fdi"]) if data.get("fdi") is not None else None,
            confidence=float(data.get("confidence", 1.0)),
            clinical_status=str(data.get("clinical_status", "DEFINITE")),
            rct_associated=data.get("rct_associated"),
            lesion_subtype=data.get("lesion_subtype"),
            isolated_anatomical_suspicion=data.get("isolated_anatomical_suspicion"),
            raw_class=data.get("raw_class"),
            clinician_corrected=bool(data.get("clinician_corrected", False)),
        )
        obj.validate()
        return obj


@dataclass
class BoneLossAnnotation:
    fdi: int
    polygon_px: List[List[float]]
    rbl_percent: float
    loss_mm: Optional[float] = None
    mm_calibrated: bool = False
    stage: str = "Stage I"
    confidence: float = 0.85

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fdi": int(self.fdi),
            "polygon_px": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in self.polygon_px],
            "rbl_percent": round(float(self.rbl_percent), 2),
            "loss_mm": round(float(self.loss_mm), 2) if self.loss_mm is not None else None,
            "mm_calibrated": bool(self.mm_calibrated),
            "stage": self.stage,
            "confidence": round(float(self.confidence), 4),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BoneLossAnnotation":
        return cls(
            fdi=int(data["fdi"]),
            polygon_px=[[float(p[0]), float(p[1])] for p in data.get("polygon_px", [])],
            rbl_percent=float(data.get("rbl_percent", 0.0)),
            loss_mm=float(data["loss_mm"]) if data.get("loss_mm") is not None else None,
            mm_calibrated=bool(data.get("mm_calibrated", False)),
            stage=str(data.get("stage", "Stage I")),
            confidence=float(data.get("confidence", 0.85)),
        )


@dataclass
class PanoramaHiTLDocument:
    """
    Canonical Data Contract bridging:
    Dental_008 (Seed Inference) -> Dental_015 (Canvas 2D Overlay & HiTL Correction) -> Dental_000 (Golden JSON Store).
    All stored spatial coordinates (bbox_xyxy, polygon_px) are in original image pixel coordinates [0..width, 0..height],
    with lossless conversion helpers to/from Dental_015's normalized [0..1] SSOT UI coordinates.
    """

    image_meta: PanoramaImageMeta
    teeth: List[ToothAnnotation] = field(default_factory=list)
    lesions: List[LesionAnnotation] = field(default_factory=list)
    bone_loss: List[BoneLossAnnotation] = field(default_factory=list)
    missing_fdi: List[int] = field(default_factory=list)
    impacted_teeth: List[Dict[str, Any]] = field(default_factory=list)
    hitl_status: str = "seed"  # "seed" | "in_review" | "verified_golden"
    annotator: Optional[str] = None
    source_model: str = "Dental_008"
    document_id: str = field(default_factory=lambda: f"HITL-{uuid.uuid4().hex[:12].upper()}")
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        self.image_meta.validate()
        for tooth in self.teeth:
            tooth.validate(allow_unknown_fdi=True)
        for lesion in self.lesions:
            lesion.validate()

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "document_id": self.document_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "hitl_status": self.hitl_status,
            "annotator": self.annotator,
            "source_model": self.source_model,
            "image_meta": self.image_meta.to_dict(),
            "teeth": [t.to_dict() for t in self.teeth],
            "lesions": [l.to_dict() for l in self.lesions],
            "bone_loss": [b.to_dict() for b in self.bone_loss],
            "missing_fdi": [int(m) for m in self.missing_fdi],
            "impacted_teeth": list(self.impacted_teeth),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def save_json(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.updated_at = _utc_now_iso()
        out_path.write_text(self.to_json(indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PanoramaHiTLDocument":
        doc = cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            document_id=str(data.get("document_id") or f"HITL-{uuid.uuid4().hex[:12].upper()}"),
            created_at=str(data.get("created_at") or _utc_now_iso()),
            updated_at=str(data.get("updated_at") or _utc_now_iso()),
            hitl_status=str(data.get("hitl_status", "seed")),
            annotator=data.get("annotator"),
            source_model=str(data.get("source_model", "Dental_008")),
            image_meta=PanoramaImageMeta.from_dict(data["image_meta"]),
            teeth=[ToothAnnotation.from_dict(t) for t in data.get("teeth", [])],
            lesions=[LesionAnnotation.from_dict(l) for l in data.get("lesions", [])],
            bone_loss=[BoneLossAnnotation.from_dict(b) for b in data.get("bone_loss", [])],
            missing_fdi=[int(m) for m in data.get("missing_fdi", [])],
            impacted_teeth=list(data.get("impacted_teeth", []) or []),
        )
        doc.validate()
        return doc

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "PanoramaHiTLDocument":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_ssot_findings(self) -> Dict[str, Any]:
        """Serialize spatial findings into Dental_015 normalized [0..1] FinalReportResponse.findings format."""
        w, h = self.image_meta.width, self.image_meta.height
        teeth_out = []
        super_out = []
        for t in self.teeth:
            nb = bbox_xyxy_to_norm_xywh(t.bbox_xyxy, w, h)
            poly_norm = polygon_px_to_norm(t.ensure_polygon(), w, h)
            entry = {
                "instanceId": t.instance_id,
                "toothNumber": int(t.fdi),
                "x": nb["x"],
                "y": nb["y"],
                "w": nb["w"],
                "h": nb["h"],
                "polygon": poly_norm,
                "confidence": round(float(t.confidence), 4),
                "uncertain": bool(t.uncertain),
                "isSupernumerary": bool(t.is_supernumerary or int(t.fdi) in SUPERNUMERARY_FDI),
                "restorationTags": list(t.restoration_tags),
                "clinicianCorrected": bool(t.clinician_corrected),
                "originalToothNumber": t.original_fdi,
            }
            teeth_out.append(entry)
            if entry["isSupernumerary"]:
                super_out.append(entry)

        caries_out = []
        periapical_out = []
        restorations_out = []
        for l in self.lesions:
            nb = bbox_xyxy_to_norm_xywh(l.bbox_xyxy, w, h)
            if l.category == "caries":
                caries_out.append(
                    {
                        "instanceId": l.instance_id,
                        "x": nb["x"],
                        "y": nb["y"],
                        "w": nb["w"],
                        "h": nb["h"],
                        "confidence": l.confidence,
                        "label": l.label,
                        "toothNumber": l.fdi,
                        "clinicalStatus": l.clinical_status,
                        "clinicianCorrected": l.clinician_corrected,
                    }
                )
            elif l.category == "periapical":
                periapical_out.append(
                    {
                        "instanceId": l.instance_id,
                        "x": nb["x"],
                        "y": nb["y"],
                        "w": nb["w"],
                        "h": nb["h"],
                        "confidence": l.confidence,
                        "label": l.label,
                        "toothNumber": l.fdi,
                        "clinicalStatus": l.clinical_status,
                        "rctAssociated": l.rct_associated,
                        "lesionSubtype": l.lesion_subtype,
                        "isolatedAnatomicalSuspicion": l.isolated_anatomical_suspicion,
                        "clinicianCorrected": l.clinician_corrected,
                    }
                )
            elif l.category == "restoration":
                restorations_out.append(
                    {
                        "instanceId": l.instance_id,
                        "toothNumber": l.fdi,
                        "type": l.label,
                        "confidence": l.confidence,
                        "x": nb["x"],
                        "y": nb["y"],
                        "w": nb["w"],
                        "h": nb["h"],
                        "rctAssociated": l.rct_associated,
                        "rawClass": l.raw_class,
                        "clinicianCorrected": l.clinician_corrected,
                    }
                )

        bone_loss_out = [
            {
                "points": polygon_px_to_norm(b.polygon_px, w, h),
                "confidence": b.confidence,
                "label": "Alveolar Bone Loss",
                "toothNumber": b.fdi,
                "rblPercent": b.rbl_percent,
                "lossMm": b.loss_mm,
                "mmCalibrated": b.mm_calibrated,
                "stage": b.stage,
            }
            for b in self.bone_loss
        ]

        return {
            "teeth": teeth_out,
            "supernumeraryTeeth": super_out,
            "caries": caries_out,
            "periapicalLesions": periapical_out,
            "restorations": restorations_out,
            "boneLoss": bone_loss_out,
            "impactedTeeth": list(self.impacted_teeth),
            "missingTeeth": {
                "verified_missing": list(self.missing_fdi),
                "uncertain_missing": [],
                "status": "FDI_ACTIVE",
            },
        }

    @classmethod
    def from_ssot_report(
        cls,
        ssot_report: Dict[str, Any],
        hitl_status: str = "verified_golden",
        annotator: Optional[str] = None,
    ) -> "PanoramaHiTLDocument":
        """Convert a Dental_015 FinalReportResponse (after clinician HiTL edits) into a canonical PanoramaHiTLDocument."""
        img_meta_raw = ssot_report.get("imageMetadata", {})
        w = int(img_meta_raw.get("width", 0))
        h = int(img_meta_raw.get("height", 0))
        spacing_raw = img_meta_raw.get("pixelSpacingMm") or img_meta_raw.get("pixel_spacing_mm")
        spacing = (
            (float(spacing_raw[0]), float(spacing_raw[1]))
            if isinstance(spacing_raw, (list, tuple)) and len(spacing_raw) == 2
            else None
        )
        image_meta = PanoramaImageMeta(
            filename=str(img_meta_raw.get("filename", "panorama.png")),
            width=w,
            height=h,
            sha256_hash=str(img_meta_raw.get("sha256_hash", "")),
            source_format=str(img_meta_raw.get("source_format", "PNG")),
            pixel_spacing_mm=spacing,
            is_calibrated=bool(img_meta_raw.get("is_calibrated", spacing is not None)),
            midline_x=float(img_meta_raw["midline_x"]) if img_meta_raw.get("midline_x") is not None else None,
        )

        findings = ssot_report.get("findings", {})
        teeth: List[ToothAnnotation] = []
        for t in findings.get("teeth", []) or []:
            bbox_px = norm_xywh_to_bbox_xyxy(t, w, h)
            poly_px = (
                polygon_norm_to_px(t["polygon"], w, h)
                if t.get("polygon")
                else []
            )
            fdi = int(t.get("toothNumber", 0))
            teeth.append(
                ToothAnnotation(
                    instance_id=str(t.get("instanceId") or f"tooth-{uuid.uuid4().hex[:8]}"),
                    fdi=fdi,
                    bbox_xyxy=bbox_px,
                    polygon_px=poly_px,
                    confidence=float(t.get("confidence", 1.0)),
                    uncertain=bool(t.get("uncertain", False)),
                    is_supernumerary=bool(t.get("isSupernumerary", fdi in SUPERNUMERARY_FDI)),
                    restoration_tags=list(t.get("restorationTags", []) or []),
                    clinician_corrected=bool(t.get("clinicianCorrected", False)),
                    original_fdi=int(t["originalToothNumber"]) if t.get("originalToothNumber") is not None else None,
                )
            )

        lesions: List[LesionAnnotation] = []
        for c in findings.get("caries", []) or []:
            c_conf = float(c.get("confidence", 1.0))
            lesions.append(
                LesionAnnotation(
                    instance_id=str(c.get("instanceId") or f"lesion-{uuid.uuid4().hex[:8]}"),
                    category="caries",
                    label=str(c.get("label") or "Caries"),
                    bbox_xyxy=norm_xywh_to_bbox_xyxy(c, w, h),
                    fdi=int(c["toothNumber"]) if c.get("toothNumber") is not None else None,
                    confidence=c_conf,
                    clinical_status=str(
                        c.get("clinicalStatus")
                        or ("DEFINITE" if c_conf >= 0.45 else "REVIEW_REQUIRED")
                    ),
                    clinician_corrected=bool(c.get("clinicianCorrected", False)),
                )
            )
        for p in findings.get("periapicalLesions", []) or []:
            p_conf = float(p.get("confidence", 1.0))
            lesions.append(
                LesionAnnotation(
                    instance_id=str(p.get("instanceId") or f"lesion-{uuid.uuid4().hex[:8]}"),
                    category="periapical",
                    label=str(p.get("label") or "Periapical Lesion"),
                    bbox_xyxy=norm_xywh_to_bbox_xyxy(p, w, h),
                    fdi=int(p["toothNumber"]) if p.get("toothNumber") is not None else None,
                    confidence=p_conf,
                    clinical_status=str(
                        p.get("clinicalStatus")
                        or ("DEFINITE" if p_conf >= 0.50 else "REVIEW_REQUIRED")
                    ),
                    rct_associated=p.get("rctAssociated"),
                    lesion_subtype=p.get("lesionSubtype"),
                    isolated_anatomical_suspicion=p.get("isolatedAnatomicalSuspicion"),
                    clinician_corrected=bool(p.get("clinicianCorrected", False)),
                )
            )
        for r in findings.get("restorations", []) or []:
            lesions.append(
                LesionAnnotation(
                    instance_id=str(r.get("instanceId") or f"lesion-{uuid.uuid4().hex[:8]}"),
                    category="restoration",
                    label=str(r.get("type") or "Restoration"),
                    bbox_xyxy=norm_xywh_to_bbox_xyxy(r, w, h),
                    fdi=int(r["toothNumber"]) if r.get("toothNumber") is not None else None,
                    confidence=float(r.get("confidence", 1.0)),
                    rct_associated=r.get("rctAssociated"),
                    raw_class=r.get("rawClass"),
                    clinician_corrected=bool(r.get("clinicianCorrected", False)),
                )
            )

        bone_loss: List[BoneLossAnnotation] = []
        for b in findings.get("boneLoss", []) or []:
            if b.get("toothNumber") is None:
                continue
            bone_loss.append(
                BoneLossAnnotation(
                    fdi=int(b["toothNumber"]),
                    polygon_px=polygon_norm_to_px(b.get("points", []), w, h),
                    rbl_percent=float(b.get("rblPercent") or 0.0),
                    loss_mm=float(b["lossMm"]) if b.get("lossMm") is not None else None,
                    mm_calibrated=bool(b.get("mmCalibrated", False)),
                    stage=str(b.get("stage") or "Stage I"),
                    confidence=float(b.get("confidence", 0.85)),
                )
            )

        missing_fdi = [
            int(m)
            for m in (findings.get("missingTeeth", {}) or {}).get("verified_missing", [])
        ]
        impacted_teeth = list(findings.get("impactedTeeth", []) or [])

        return cls(
            image_meta=image_meta,
            teeth=teeth,
            lesions=lesions,
            bone_loss=bone_loss,
            missing_fdi=missing_fdi,
            impacted_teeth=impacted_teeth,
            hitl_status=hitl_status,
            annotator=annotator,
            document_id=str(ssot_report.get("reportId") or f"HITL-{uuid.uuid4().hex[:12].upper()}"),
        )
