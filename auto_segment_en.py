# auto_segment.py
import os
import cv2
import json
from ultralytics import YOLO

def get_classes(model_path):
    """Extract class names from a .pt model, always returning a list[str]"""
    import torch
    print(f"[DEBUG] Loading model to get classes: {model_path}")
    model = torch.load(model_path, map_location='cpu')
    names = None
    if hasattr(model, 'names'):
        names = model.names
    elif 'model' in model and hasattr(model['model'], 'names'):
        names = model['model'].names
    if names is None:
        print("[WARNING] No class information found, using default classes")
        return ["class_0", "class_1"]
    if isinstance(names, dict):
        max_key = max(names.keys())
        class_list = [names[i] for i in range(max_key + 1)]
        print(f"[DEBUG] Detected dict for classes, converted to ordered list. Length: {len(class_list)}")
        return class_list
    elif isinstance(names, (list, tuple)):
        return list(names)
    else:
        try:
            return list(names)
        except Exception as e:
            print(f"[ERROR] Failed to convert classes to list: {e}, using defaults")
            return ["class_0", "class_1"]

def save_labelme_json(image_path, label_path, shapes, image_height, image_width):
    """Save as LabelMe-compatible JSON format, with imagePath relative to label_path"""
    import os
    from pathlib import Path
    # Convert paths to Path objects (handles cross-platform paths automatically)
    image_abs = Path(image_path).resolve()
    label_dir = Path(label_path).parent.resolve()
    # Calculate relative path: from label_dir to image_abs
    try:
        relative_img_path = os.path.relpath(image_abs, label_dir)
    except ValueError:
        # On Windows, paths on different drives (e.g., C:\ and D:\) can't be made relative.
        # Fall back to just the filename or the absolute path.
        relative_img_path = image_abs.name # or str(image_abs) if absolute paths are acceptable
    labelme_data = {
        "version": "5.4.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": str(relative_img_path),
        "imageData": None,
        "imageHeight": image_height,
        "imageWidth": image_width
    }
    with open(label_path, 'w', encoding='utf-8') as f:
        json.dump(labelme_data, f, ensure_ascii=False, indent=2)

def run_auto_annotation(model_path, image_dir, label_dir, conf_threshold=0.25, selected_classes=None):
    print(f"[TRACE] auto_annotator.py → Received selected_classes = {selected_classes}")
    if not os.path.exists(label_dir):
        os.makedirs(label_dir)
    img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(img_exts)]
    all_class_names = get_classes(model_path)
    print(f"[TRACE] All model classes (Total: {len(all_class_names)}): {all_class_names[:5]}...")
    model = YOLO(model_path)
    if selected_classes is None:
        selected_classes = all_class_names
    selected_set = set(selected_classes)
    filtered_class_names = [name for name in all_class_names if name in selected_set]
    print(f"[DEBUG] Final classes to annotate: {filtered_class_names}")
    total_images = len(image_files)
    processed = 0
    for img_name in image_files:
        img_path = os.path.join(image_dir, img_name)
        image = cv2.imread(img_path)
        if image is None:
            continue
        h, w = image.shape[:2]
        results = model(image, conf=conf_threshold, verbose=False)
        result = results[0]
        # Build LabelMe shapes list
        shapes = []
        if result.masks is None:
            print(f"[WARNING] Image {img_name} has no segmentation masks. Please ensure you are using a *-seg.pt model.")
        else:
            boxes = result.boxes
            masks = result.masks
            for i in range(len(boxes)):
                old_cls_id = int(boxes.cls[i].item())
                if old_cls_id >= len(all_class_names):
                    cls_name = "unknown"
                else:
                    cls_name = all_class_names[old_cls_id]
                if cls_name not in selected_set:
                    print(f"[DEBUG] Skipping unselected class: ID={old_cls_id}, Name='{cls_name}'")
                    continue
                mask = masks.xy[i] # shape: (N, 2), dtype: float64, pixel coordinates
                if len(mask) == 0:
                    continue
                # Convert to List[List[float]]
                points = mask.tolist()
                shape = {
                    "label": cls_name,
                    "points": points,
                    "group_id": None,
                    "description": "",
                    "shape_type": "polygon",
                    "flags": {}
                }
                shapes.append(shape)
        # Save as LabelMe JSON
        json_name = os.path.splitext(img_name)[0] + '.json'
        json_path = os.path.join(label_dir, json_name)
        save_labelme_json(img_path, json_path, shapes, h, w)
        processed += 1
        yield processed, total_images

def preview_detection(model_path, image_path, conf_threshold=0.25, selected_classes=None):
    image = cv2.imread(image_path)
    if image is None:
        return None
    model = YOLO(model_path)
    all_class_names = get_classes(model_path)
    if selected_classes:
        selected_set = set(selected_classes)
        keep_ids = [i for i, name in enumerate(all_class_names) if name in selected_set]
        results = model(image, conf=conf_threshold, classes=keep_ids, verbose=False)
    else:
        results = model(image, conf=conf_threshold, verbose=False)
    annotated = results[0].plot()
    return annotated