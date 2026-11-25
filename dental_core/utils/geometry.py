def calculate_iou(boxA, boxB):
    """
    단순 교차 영역 면적 비율 (Intersection over Area of Lesion)
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    return interArea / float(boxAArea) if boxAArea > 0 else 0

def map_lesions_to_fdi(caries_data, tooth_roi_data):
    """
    Geometrically map lesion bounding boxes to tooth FDI labels using IoA.
    """
    if not caries_data or not caries_data.get('boxes'):
        return []

    boxes = caries_data.get('boxes') or []
    labels = caries_data.get('labels') or []
    scores = caries_data.get('scores') or caries_data.get('confidences') or []

    tooth_boxes = (tooth_roi_data or {}).get('boxes') or []
    tooth_fdis = (tooth_roi_data or {}).get('fdi_labels') or []

    mapped = []
    for i, lesion_box in enumerate(boxes):
        lesion_label = labels[i] if i < len(labels) else "Unknown"
        confidence = float(scores[i]) if i < len(scores) else 1.0
        best_iou = 0.0
        best_fdi = "Unknown"

        for j, tooth_box in enumerate(tooth_boxes):
            fdi = tooth_fdis[j] if j < len(tooth_fdis) else "Unknown"
            iou = calculate_iou(lesion_box, tooth_box)
            if iou > best_iou:
                best_iou = iou
                best_fdi = fdi

        mapped.append({
            'lesion_type': lesion_label,
            'box': lesion_box,
            'fdi': best_fdi,
            'confidence': confidence,
        })

    return mapped
