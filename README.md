# YOLO Instance Segmentation Auto-Annotation Tool

![Python](https://img.shields.io/badge/Python-3.7%2B-blue?logo=python)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15%2B-blue)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-orange)

A desktop GUI application that uses YOLO segmentation models (e.g., `yolov8n-seg.pt`) to automatically generate **polygon-based annotations** in **LabelMe JSON format**. Perfect for bootstrapping instance segmentation datasets.

> 💡 **Tip**: Use this tool with a trained `-seg.pt` model to get mask/polygon outputs instead of bounding boxes.

## 🖼️ Preview
![Application Preview](https://github.com/PainLxrd/YoloSegAutoLabel/blob/main/preview.png?raw=true)

## ✨ Features

- **Intuitive GUI** built with PyQt5 for easy operation.
- **Supports YOLOv5/v8 segmentation models** (`.pt` files).
- **Class filtering**: Annotate only the object classes you need.
- **Real-time preview** of segmentation masks on your images.
- **Adjustable confidence threshold** for fine-tuning results.
- **Batch processing** of entire image directories.
- **Exports to LabelMe JSON format**, compatible with popular annotation tools.
- Automatically saves relative image paths in JSON files.

## 🚀 Installation & Run

1. **Download the project**  
   Clone or download this repository to your local machine.

2. **Install dependencies**  
   Install required packages from `requirements.txt` (recommended in a virtual environment):
   ```bash
   pip install -r requirements.txt
3. **Prepare your model**  
Place your trained YOLO segmentation model (e.g., best-seg.pt) into the models/ folder.
4. **Run the application**  
python main_segment_en.py
## 🛠️ Usage

1. **Select a model** from the dropdown (must be a `-seg.pt` model).
2. **Choose classes** to annotate using the checklist.
3. **Set input image directory** and **output label directory**.
4. **Adjust confidence threshold** using the slider.
5. Click **"Load & Preview Images"** to see segmentation results.
6. Click **"Start Auto-Annotation"** to process all images.

The tool will generate one `.json` file per image in your output directory, following the [LabelMe format](https://github.com/wkentaro/labelme).

Author: YouLuoYuan TuBoShu ，QQ Group: 307531422，Web Site：www.youluoyuan.com
