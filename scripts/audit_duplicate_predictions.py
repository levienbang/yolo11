"""Reproduce the report's duplicate-prediction criterion; save all evidence, never target a count."""
import csv
import hashlib
import html
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
try:
    import torchvision
except RuntimeError as error:
    if 'torchvision::nms does not exist' not in str(error):
        raise
    for key in list(sys.modules):
        if key == 'torchvision' or key.startswith('torchvision.'):
            del sys.modules[key]
    _nms_schema = torch.library.Library('torchvision', 'DEF')
    _nms_schema.define('nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor')
    import torchvision
from ultralytics.utils.nms import TorchNMS
torchvision.ops.nms = TorchNMS.nms
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from prepare_vietnam_segmentation import load_polygons, names_from_yaml
from evaluation_metrics import region, region_iou, box_iou

DATA = ROOT / 'datasets/vietnam-seg-review-100'
OUT = ROOT / 'outputs/duplicate-audit'


def match(ious, scores, policy):
    pairs, used = {}, set()
    if policy == 'confidence':
        for i in sorted(range(len(scores)), key=lambda i: (-scores[i], i)):
            candidates = [j for j in range(ious.shape[1]) if j not in used]
            if not candidates:
                continue
            j = max(candidates, key=lambda j: ious[i, j])
            if ious[i, j] >= .5:
                pairs[i] = j
                used.add(j)
    else:
        candidates = [(float(ious[i, j]), i, j) for i, j in zip(*np.where(ious >= .5))]
        for _, i, j in sorted(candidates, reverse=True):
            if i not in pairs and j not in used:
                pairs[i] = j
                used.add(j)
    duplicates = []
    for i in range(len(scores)):
        if i in pairs or not ious.shape[1]:
            continue
        j = int(ious[i].argmax())
        owners = [k for k, g in pairs.items() if g == j]
        if ious[i, j] >= .5 and owners:
            duplicates.append((owners[0], i, j))
    return pairs, duplicates


def panel(image, masks, colors, boxes, labels, title):
    canvas = image.copy()
    for mask, color in zip(masks, colors):
        canvas[mask] = (.75 * canvas[mask] + .25 * np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, 2)
    for box, color, label in zip(boxes, colors, labels):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, label, (max(0, x1), max(16, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1, cv2.LINE_AA)
    header = np.full((42, image.shape[1], 3), 245, np.uint8)
    cv2.putText(header, title, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, .55, (20,20,20), 1, cv2.LINE_AA)
    return np.vstack([header, canvas])


def main():
    first_only = '--first' in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'cases').mkdir(exist_ok=True)
    (OUT / 'cache').mkdir(exist_ok=True)
    weights = ROOT / 'weights/yolo-large/yolo11l-seg.pt'
    model = YOLO(str(weights))
    names = model.names
    classes = [i for i, n in names.items() if n in ('car', 'truck', 'bus', 'motorcycle')]
    gt_names = names_from_yaml(DATA / 'dataset.yaml')
    manifest = list(csv.DictReader((DATA / 'manifest.csv').open(encoding='utf-8')))
    cases, all_records, totals = [], [], {'confidence': 0, 'iou': 0}
    for number, row in enumerate(manifest, 1):
        image = cv2.imread(str(DATA / row['image_path']))
        gt = load_polygons(DATA / row['label_path'], gt_names, image.shape[:2])
        gt_masks = []
        for g in gt:
            m = np.zeros(image.shape[:2], np.uint8)
            cv2.fillPoly(m, [g['pixels']], 1)
            gt_masks.append(m.astype(bool))
        cache = OUT / 'cache' / f'{number:03}.npz'
        if cache.exists():
            saved = np.load(cache)
            boxes, masks = saved['boxes'], saved['masks']
        else:
            result = model.predict(image, classes=classes, conf=.25, iou=.7, imgsz=960,
                                   max_det=300, retina_masks=True, agnostic_nms=False,
                                   device='cpu', verbose=False)[0]
            boxes = result.boxes.data.cpu().numpy()
            masks = result.masks.data.cpu().numpy() > .5 if result.masks is not None else np.empty((0,*image.shape[:2]),bool)
            np.savez_compressed(cache, boxes=boxes, masks=masks)
        assert len(boxes) == len(masks)
        gr, pr = [region(m) for m in gt_masks], [region(m) for m in masks]
        ious = np.array([[region_iou(p,g) for g in gr] for p in pr], dtype=float).reshape(len(pr),len(gr))
        scores = boxes[:,4] if len(boxes) else []
        results = {policy: match(ious, scores, policy) for policy in totals}
        for policy in totals:
            totals[policy] += len(results[policy][1])
        all_records.append({'image':row['filename'], 'gt_count':len(gt), 'predictions':boxes.tolist(),
                            'mask_iou_to_gt':ious.tolist(),
                            'duplicates':{k:[list(t) for t in v[1]] for k,v in results.items()}})
        # Render the union of both documented matching-policy variants.
        candidates = sorted(set(t for v in results.values() for t in v[1]))
        for a,b,g in candidates:
            ident = len(cases)+1
            labels = [f'P{i}: {names[int(boxes[i,5])]} {boxes[i,4]:.3f}' for i in (a,b)]
            union = np.logical_or(masks[a],masks[b]).sum()
            pm_iou = float(np.logical_and(masks[a],masks[b]).sum()/union) if union else 0.
            record = {'case':ident,'image':row['filename'],'pred_a':int(a),'pred_b':int(b),'gt':int(g),
                      'class_a':names[int(boxes[a,5])],'class_b':names[int(boxes[b,5])],
                      'score_a':float(boxes[a,4]),'score_b':float(boxes[b,4]),
                      'iou_a_gt':float(ious[a,g]),'iou_b_gt':float(ious[b,g]),
                      'box_iou_ab':box_iou(boxes[a,:4],boxes[b,:4]),'mask_iou_ab':pm_iou,
                      'policies':[k for k,v in results.items() if (a,b,g) in v[1]]}
            colors = [(0,145,255),(220,80,200)]
            h,w = image.shape[:2]
            gt_boxes = [(t['box']*np.array([w,h,w,h])).tolist() for t in gt]
            full = panel(image,gt_masks,[(40,210,50)]*len(gt),gt_boxes,[f'GT{i}' for i in range(len(gt))],'ALL GROUND-TRUTH LABELS')
            pred = panel(image,[masks[a],masks[b]],colors,[boxes[a,:4],boxes[b,:4]],labels,'TWO FINAL YOLO PREDICTIONS (after NMS)')
            target = panel(image,[gt_masks[g]],[(40,210,50)],[gt_boxes[g]],[f'GT{g}'],'SHARED GT: mask IoU >= 0.5 for both')
            evidence = np.hstack([full,pred,target])
            filename = f'cases/case-{ident:03}.jpg'
            cv2.imwrite(str(OUT/filename), evidence)
            record['file']=filename
            cases.append(record)
            if first_only:
                (OUT/'first-case.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
                print('FIRST_CASE',json.dumps(record,ensure_ascii=False),flush=True)
                return
        print(f'{number}/100 images; duplicates={totals}; evidence panels={len(cases)}',flush=True)
    summary = {'settings':{'conf':.25,'nms_iou':.7,'imgsz':960,'retina_masks':True,'max_det':300,'agnostic_nms':False,'device':'cpu'},
               'versions':{'ultralytics':ultralytics.__version__,'torch':torch.__version__},
               'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
               'images':len(manifest),'gt':sum(r['gt_count'] for r in all_records),
               'duplicate_pairs_by_matching_policy':totals,'distinct_rendered_cases':len(cases),
               'report_claim':27,'limitation':'Independent reconstruction: original split_merge_experiment.py is absent. Both matching variants are class-agnostic. No spatial filter: pairs sharing GT at mask IoU >= .5 have intersecting prediction masks.',
               'cases':cases}
    convert = lambda v: v.item() if isinstance(v, np.generic) else str(v)
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=convert),encoding='utf-8')
    (OUT/'prediction_records.json').write_text(json.dumps(all_records,ensure_ascii=False,default=convert),encoding='utf-8')
    cards=[]
    for c in cases:
        cards.append(f'<article><h2>Cặp {c["case"]}: {html.escape(c["class_a"])} / {html.escape(c["class_b"])}</h2><p>{html.escape(c["image"])}</p><p>IoU mặt nạ với GT: {c["iou_a_gt"]:.3f} và {c["iou_b_gt"]:.3f}. IoU hai hộp: {c["box_iou_ab"]:.3f}. IoU hai mặt nạ: {c["mask_iou_ab"]:.3f}.</p><a href="{c["file"]}"><img src="{c["file"]}" loading="lazy" alt="Ba khung: tất cả nhãn chuẩn, hai dự đoán YOLO và nhãn cùng khớp"></a></article>')
    page='<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kiểm chứng dự đoán trùng</title><style>body{font:18px/1.6 system-ui;background:#f4f6fa;color:#182230;margin:32px auto;max-width:1500px;padding:0 24px}h1{font-size:34px}article{background:white;padding:24px;border-radius:16px;margin:24px 0}img{width:100%}p{overflow-wrap:anywhere}a{color:#1664bd}</style><h1>Kiểm chứng “27 cặp dự đoán trùng”</h1>'
    page+=f'<p>Chạy lại YOLO11l-seg trên {len(manifest)} ảnh. Ghép ưu tiên confidence: <b>{totals["confidence"]} cặp</b>; ưu tiên IoU: <b>{totals["iou"]} cặp</b>. Báo cáo ghi 27 cặp.</p><p>Đây là các dự đoán cuối sau NMS. Nhãn “trùng” được suy ra bằng IoU, chưa thay thế kiểm tra bằng mắt. Cam/tím: hai dự đoán; xanh lá: nhãn chuẩn. Nhấn ảnh để xem kích thước đầy đủ.</p><p>Không tìm thấy script thí nghiệm gốc. Lần chạy này tái dựng tiêu chí trong báo cáo, lưu hai cách ghép để kiểm tra độ nhạy. Cấu hình: confidence 0.25, NMS IoU 0.7, imgsz 960, NMS theo lớp.</p><p><a href="summary.json">Số liệu và cấu hình</a> · <a href="prediction_records.json">Toàn bộ dự đoán và ma trận IoU</a></p>'
    page+=''.join(cards) if cards else '<article><h2>Không tìm thấy cặp đạt tiêu chí</h2><p>Lần chạy này không tái lập được 27 cặp trong báo cáo. Không có ảnh cặp trùng để xuất.</p></article>'
    (OUT/'index.html').write_text(page+'</html>',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
