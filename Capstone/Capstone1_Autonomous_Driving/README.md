# Capstone 1: Autonomous Driving

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ihfc-capstone1-autodriving.streamlit.app)

**Live app:** https://ihfc-capstone1-autodriving.streamlit.app – upload a road photo and see vehicles boxed and labelled by the trained YOLOv8s, plus an interactive Tesla fatal-crash dashboard with year, country and Autopilot filters.

Autonomous vehicles and intelligent transport systems need to detect vehicles in real time for tracking, counting and incident response.
Part 1 trains a CNN object detector that **classifies and localises** vehicles in road images. Part 2 analyses fatal Tesla crashes to understand **Autopilot usage and its effect on road safety**.

## Results

### Part 1: Vehicle detection ([notebook](part_a_vehicle_detection/notebook.ipynb))
| Step | Result |
|---|---|
| Folders | Parent `vehicle_detection/` with child folders `raw/`, `dataset/images|labels/{train,val,test}`, `runs/` and `models/` |
| Data prep | 5,626 images, 17,967 boxes, 11 classes. CSV boxes converted to YOLO format (each normalised by its own image size) and checked visually. Split 70/20/10 → 3,938 / 1,125 / 563 images |
| Architecture comparison (5 epochs each, val mAP@0.5) | YOLOv8n 0.505, **YOLOv8s 0.603**, YOLO11s 0.575, so **YOLOv8s** chosen (COCO-pretrained, one-stage, real-time) |
| Training | 60 epochs on a T4 (71 min) with mosaic/flip/scale/HSV augmentation; best val mAP@0.5 0.695 |
| **Test results** | **mAP@0.5 0.655**, mAP@0.5:0.95 0.489, precision 0.66, recall 0.61 |
| Best classes (AP@0.5) | articulated truck 0.95, bus 0.93, **car 0.92**, pickup truck 0.87 |
| Weak classes | motorized_vehicle 0.45 (ambiguous catch-all label), single_unit_truck 0.48, work_van 0.59, non-motorized_vehicle 0.03 (7 test boxes) |
| Inference | ≈18 ms/image (≈55 FPS); vehicles boxed and labelled correctly in day, night and crowded scenes |

![Sample detections](part_a_vehicle_detection/outputs/inference_samples.png)

### Part 2: Tesla deaths and Autopilot ([notebook](part_b_tesla_analysis/notebook.ipynb))
| Question | Answer |
|---|---|
| Data after cleaning | **294 fatal events, 353 deaths**, 2013-04 → 2023-01. Removed 13 spreadsheet footer rows (totals, notes), fixed a `Year = 202` typo, dropped 8 columns (links, notes, victims' names) |
| Events over time | 5 (2015) → 93 (2022): rising with fleet growth |
| Day of week | Weekends hold **34.7%** of events (28.6% if evenly spread) |
| Country / state | **USA 73%** (22 countries); **California 42%** of US events, then Florida |
| Victims per accident | **84%** of accidents have 1 death (mean 1.2, max 4) |
| Tesla driver died | **117 events (40%)** |
| ≥1 Tesla occupant died | **47%** of events; in the rest, all victims were outside the Tesla |
| Cyclist / pedestrian died | **44 events (15%)**, 46 victims |
| Occupant **and** cyclist/pedestrian died | **1 event** |
| Collisions killing people in other vehicles | **110 events (37%)**, 130 victims, the largest victim group |
| Models | Unknown for 62%; among known: Model S 45, Model 3 39, Model X 17, Model Y 10 |
| Autopilot | **Claimed in 35 events (12%)**, **verified in 16 (5.4%)** = 19 of 353 deaths. Verified cases often involve hitting stationary trucks/barriers or motorcyclists/pedestrians |

All column totals match the spreadsheet's own footer row (353 deaths, 117 drivers, 130 other-vehicle, 46 cyclist/pedestrian, 19 verified Autopilot deaths).

## Structure
```
Capstone1_Autonomous_Driving/
├── part_a_vehicle_detection/  notebook.ipynb (Colab T4), outputs/ (label checks, curves, metrics, sample detections)
├── part_b_tesla_analysis/     notebook.ipynb, outputs/ (charts + cleaned CSV)
├── images/                    flowcharts
└── CAPSTONE1_GUIDE.md         step-by-step guide
```

## How to run
- **Part 1:** open the notebook in Colab, select a T4 GPU, upload `capstone1_images.zip` (`Images/` + `labels.csv`, or its `.partNN` pieces) to `/content`, then Run all.
  - The notebook builds the parent folder `vehicle_detection/` with `raw/`, `dataset/`, `runs/` and `models/`.
  - It converts the CSV boxes to YOLO format, splits 70/20/10, compares 3 YOLO variants, trains, evaluates and runs inference.
- **Part 2:** runs locally (`pandas matplotlib seaborn`) and reads `../../Datasets/Capstone 1/Part 2/Tesla - Deaths.csv` (latin-1).

## Data quality issues found
- `labels.csv` has no header row and covers 110,000 image ids, but only 5,626 images exist. It's filtered to their **17,967 boxes**.
- Images come in two sizes (720×480 and 342×228), so each box is normalised by its own image's size.
- Classes are 127× imbalanced (car vs motorcycle).
- The Tesla CSV is latin-1 encoded. Its headers are padded with spaces, its counts use `-` for zero, and it has footer rows.

## Limits
- **Part 1:** rare classes have very few training boxes, and many vehicles are tiny (median box is 0.8% of the image).
- **Part 2:** a crowd-sourced list rather than official statistics. There's no exposure data (miles driven, fleet size), so rates can't be compared. Model and Autopilot status are mostly unknown.
