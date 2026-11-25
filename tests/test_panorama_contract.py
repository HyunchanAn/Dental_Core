from pathlib import Path
import sys
import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dental_core import (
    SCHEMA_VERSION,
    PERMANENT_FDI,
    DECIDUOUS_FDI,
    SUPERNUMERARY_FDI,
    validate_fdi_number,
    bbox_xyxy_to_norm_xywh,
    norm_xywh_to_bbox_xyxy,
    polygon_px_to_norm,
    polygon_norm_to_px,
    compute_tooth_axis_and_apex,
    extract_dicom_pixel_spacing,
    load_panorama_normalized,
    PanoramaImageMeta,
    ToothAnnotation,
    LesionAnnotation,
    BoneLossAnnotation,
    PanoramaHiTLDocument,
)


def test_fdi_validation_rules():
    assert len(PERMANENT_FDI) == 32
    assert len(DECIDUOUS_FDI) == 20
    assert SUPERNUMERARY_FDI == {19, 29, 39, 49}
    assert validate_fdi_number(11) is True
    assert validate_fdi_number(48) is True
    assert validate_fdi_number(75) is True
    assert validate_fdi_number(29) is True
    assert validate_fdi_number(0, allow_unknown=False) is False
    assert validate_fdi_number(0, allow_unknown=True) is True
    assert validate_fdi_number(99) is False
    assert validate_fdi_number(30) is False


def test_coordinate_roundtrip_bbox_and_polygon():
    w, h = 2424, 1256
    orig_box = [480.0, 220.0, 565.0, 495.0]
    norm_box = bbox_xyxy_to_norm_xywh(orig_box, w, h)
    assert 0.0 <= norm_box["x"] <= 1.0
    assert 0.0 <= norm_box["y"] <= 1.0
    restored_box = norm_xywh_to_bbox_xyxy(norm_box, w, h)
    assert restored_box == pytest.approx(orig_box, abs=0.05)

    poly_px = [[480.0, 220.0], [565.0, 220.0], [560.0, 495.0], [485.0, 495.0]]
    poly_norm = polygon_px_to_norm(poly_px, w, h)
    restored_poly = polygon_norm_to_px(poly_norm, w, h)
    for p_orig, p_rest in zip(poly_px, restored_poly):
        assert p_rest == pytest.approx(p_orig, abs=0.05)


def test_compute_tooth_axis_and_apex_orientation():
    # Maxillary tooth #16: root apex should point superiorly (smaller Y)
    max_poly = [[400.0, 150.0], [440.0, 150.0], [445.0, 320.0], [395.0, 320.0]]
    max_geom = compute_tooth_axis_and_apex(16, [395.0, 150.0, 445.0, 320.0], max_poly)
    assert max_geom["is_maxillary"] is True
    assert max_geom["axis_unit_vec"][1] < 0
    assert max_geom["apex_xy"][1] == pytest.approx(150.0, abs=1.0)
    assert max_geom["crown_xy"][1] == pytest.approx(320.0, abs=1.0)

    # Mandibular tooth #36: root apex should point inferiorly (larger Y)
    mand_poly = [[800.0, 500.0], [850.0, 500.0], [848.0, 710.0], [802.0, 710.0]]
    mand_geom = compute_tooth_axis_and_apex(36, [800.0, 500.0, 850.0, 710.0], mand_poly)
    assert mand_geom["is_maxillary"] is False
    assert mand_geom["axis_unit_vec"][1] > 0
    assert mand_geom["apex_xy"][1] == pytest.approx(710.0, abs=1.0)
    assert mand_geom["crown_xy"][1] == pytest.approx(500.0, abs=1.0)


def test_load_panorama_normalized_and_spacing(tmp_path):
    img_16 = np.linspace(0, 4095, num=200 * 400, dtype=np.uint16).reshape((200, 400))
    png_path = tmp_path / "test_pano.png"
    cv2.imwrite(str(png_path), img_16)

    bgr, meta = load_panorama_normalized(png_path)
    assert bgr.dtype == np.uint8
    assert bgr.shape == (200, 400, 3)
    assert meta.width == 400
    assert meta.height == 200
    assert meta.source_format == "PNG"
    assert meta.is_calibrated is False
    assert len(meta.sha256_hash) == 64

    # Also test in-memory bytes loading
    raw_bytes = png_path.read_bytes()
    bgr2, meta2 = load_panorama_normalized(raw_bytes, filename="in_mem.png")
    assert meta2.sha256_hash == meta.sha256_hash
    assert np.array_equal(bgr, bgr2)

    assert extract_dicom_pixel_spacing({"ImagerPixelSpacing": [0.096, 0.096]}) == (0.096, 0.096)
    assert extract_dicom_pixel_spacing({"PixelSpacing": ["0.1", "0.1"]}) == (0.1, 0.1)
    assert extract_dicom_pixel_spacing({}) is None


def test_hitl_roundtrip_008_to_015_to_000_golden(tmp_path):
    # Step 1: Dental_008 seed document creation
    meta = PanoramaImageMeta(
        filename="CASE_0001.jpg",
        width=2000,
        height=1000,
        sha256_hash="a" * 64,
        source_format="JPEG",
        pixel_spacing_mm=(0.1, 0.1),
        is_calibrated=True,
        midline_x=1002.5,
    )
    seed_doc = PanoramaHiTLDocument(
        image_meta=meta,
        teeth=[
            ToothAnnotation(
                fdi=36,
                bbox_xyxy=[1200.0, 520.0, 1290.0, 740.0],
                polygon_px=[[1200.0, 520.0], [1290.0, 520.0], [1285.0, 740.0], [1205.0, 740.0]],
                confidence=0.94,
                restoration_tags=["Endodontic (RCT)"],
            ),
            ToothAnnotation(
                fdi=37,
                bbox_xyxy=[1300.0, 525.0, 1385.0, 735.0],
                confidence=0.61,
                uncertain=True,
            ),
            ToothAnnotation(
                fdi=29,
                bbox_xyxy=[1050.0, 120.0, 1095.0, 240.0],
                confidence=0.82,
                is_supernumerary=True,
            ),
        ],
        lesions=[
            LesionAnnotation(
                category="caries",
                label="Dental Caries",
                bbox_xyxy=[1310.0, 535.0, 1345.0, 575.0],
                fdi=37,
                confidence=0.79,
            ),
            LesionAnnotation(
                category="periapical",
                label="Periapical Lesion",
                bbox_xyxy=[1225.0, 725.0, 1265.0, 765.0],
                fdi=36,
                confidence=0.88,
                rct_associated=True,
            ),
        ],
        bone_loss=[
            BoneLossAnnotation(
                fdi=36,
                polygon_px=[[1200.0, 560.0], [1290.0, 560.0], [1290.0, 620.0], [1200.0, 620.0]],
                rbl_percent=28.5,
                loss_mm=4.2,
                mm_calibrated=True,
                stage="Stage II",
            )
        ],
        missing_fdi=[46],
        hitl_status="seed",
    )

    # Step 2: Export to Dental_015 normalized SSOT report format
    ssot_findings = seed_doc.to_ssot_findings()
    assert len(ssot_findings["teeth"]) == 3
    assert len(ssot_findings["supernumeraryTeeth"]) == 1
    assert ssot_findings["teeth"][0]["restorationTags"] == ["Endodontic (RCT)"]

    # Simulate clinician correction in Dental_015 UI (change #37 -> #38 and adjust box)
    ssot_findings["teeth"][1]["originalToothNumber"] = 37
    ssot_findings["teeth"][1]["toothNumber"] = 38
    ssot_findings["teeth"][1]["uncertain"] = False
    ssot_findings["teeth"][1]["clinicianCorrected"] = True
    ssot_findings["teeth"][1]["x"] = 0.655  # 1310 px

    ssot_report = {
        "reportId": seed_doc.document_id,
        "patientId": "ANON-AAAAAAAAAAAA",
        "timestamp": seed_doc.updated_at,
        "imageMetadata": seed_doc.image_meta.to_dict(),
        "findings": ssot_findings,
        "summary": "HiTL test",
    }

    # Step 3: Save corrected report as Dental_000 Golden HiTL JSON and reload
    golden_doc = PanoramaHiTLDocument.from_ssot_report(
        ssot_report,
        hitl_status="verified_golden",
        annotator="clinician_hc",
    )
    golden_path = tmp_path / "Dental_000_hitl" / "CASE_0001.golden.json"
    golden_doc.save_json(golden_path)

    reloaded = PanoramaHiTLDocument.load_json(golden_path)
    assert reloaded.schema_version == SCHEMA_VERSION
    assert reloaded.hitl_status == "verified_golden"
    assert reloaded.annotator == "clinician_hc"
    assert reloaded.image_meta.is_calibrated is True
    assert reloaded.image_meta.pixel_spacing_mm == (0.1, 0.1)
    assert reloaded.teeth[1].fdi == 38
    assert reloaded.teeth[1].original_fdi == 37
    assert reloaded.teeth[1].clinician_corrected is True
    assert reloaded.teeth[1].bbox_xyxy[0] == pytest.approx(1310.0, abs=0.5)
    assert reloaded.lesions[1].rct_associated is True
    assert reloaded.bone_loss[0].mm_calibrated is True
    assert reloaded.missing_fdi == [46]


def test_hitl_roundtrip_preserves_extended_fields_and_geometry_confidence(tmp_path):
    from dental_core.utils.geometry import map_lesions_to_fdi

    meta = PanoramaImageMeta(filename="ext.png", width=1000, height=500, sha256_hash="b" * 64)
    doc = PanoramaHiTLDocument(
        image_meta=meta,
        lesions=[
            LesionAnnotation(
                category="periapical",
                label="Periapical Lesion",
                bbox_xyxy=[100.0, 200.0, 150.0, 250.0],
                fdi=36,
                confidence=0.81,
                rct_associated=True,
                lesion_subtype="Radiolucent_Apex",
                isolated_anatomical_suspicion=False,
            ),
            LesionAnnotation(
                category="restoration",
                label="Endodontic (RCT)",
                bbox_xyxy=[110.0, 150.0, 160.0, 220.0],
                fdi=36,
                confidence=0.92,
                rct_associated=True,
                raw_class="Root_Canal_Filling",
            ),
        ],
        impacted_teeth=[{"fdi": 38, "classification": "Mesioangular", "eruption_status": "Partially Erupted"}],
    )
    ssot = doc.to_ssot_findings()
    assert ssot["periapicalLesions"][0]["lesionSubtype"] == "Radiolucent_Apex"
    assert ssot["periapicalLesions"][0]["isolatedAnatomicalSuspicion"] is False
    assert ssot["restorations"][0]["rctAssociated"] is True
    assert ssot["restorations"][0]["rawClass"] == "Root_Canal_Filling"
    assert ssot["impactedTeeth"][0]["fdi"] == 38

    rebuilt = PanoramaHiTLDocument.from_ssot_report(
        {"reportId": doc.document_id, "imageMetadata": meta.to_dict(), "findings": ssot}
    )
    saved = tmp_path / "ext.json"
    rebuilt.save_json(saved)
    loaded = PanoramaHiTLDocument.load_json(saved)
    assert loaded.impacted_teeth == doc.impacted_teeth
    assert loaded.lesions[0].lesion_subtype == "Radiolucent_Apex"
    assert loaded.lesions[0].isolated_anatomical_suspicion is False
    assert loaded.lesions[1].rct_associated is True
    assert loaded.lesions[1].raw_class == "Root_Canal_Filling"

    assert map_lesions_to_fdi({}, {}) == []
    mapped = map_lesions_to_fdi(
        {"boxes": [[10, 10, 50, 50]], "labels": ["Caries"], "scores": [0.77]},
        {"boxes": [[0, 0, 100, 100]], "fdi_labels": [36]},
    )
    assert mapped[0]["fdi"] == 36
    assert mapped[0]["confidence"] == pytest.approx(0.77)

