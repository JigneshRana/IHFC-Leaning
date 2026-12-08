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

## Files in this capstone

Back to: [Capstones overview](../README.md) · [Main README](../../README.md)

### Guides and plans
| Document | What it covers |
|---|---|
| [Step-by-step guide](CAPSTONE1_GUIDE.md) | Problem statement, data gotchas, flowcharts, every step with checks, troubleshooting |

**Jump into the guide:** [1. Problem statement](CAPSTONE1_GUIDE.md#1-problem-statement) · [2. Our data: verified facts and gotchas](CAPSTONE1_GUIDE.md#2-our-data-verified-facts-and-gotchas) · [3. Flowcharts](CAPSTONE1_GUIDE.md#3-flowcharts) · [4. Rules, debugging habits, time plan](CAPSTONE1_GUIDE.md#4-rules-debugging-habits-time-plan) · [5. Project structure (Stage 0)](CAPSTONE1_GUIDE.md#5-project-structure-stage-0) · [6. Part A: CNN vehicle detection](CAPSTONE1_GUIDE.md#6-part-a-cnn-vehicle-detection) · [7. Part B: Tesla deaths analysis](CAPSTONE1_GUIDE.md#7-part-b-tesla-deaths-analysis) · [8. Finish](CAPSTONE1_GUIDE.md#8-finish) · [9. Troubleshooting](CAPSTONE1_GUIDE.md#9-troubleshooting) · [10. Final checklist](CAPSTONE1_GUIDE.md#10-final-checklist)

### Notebooks and outputs

**Part A: vehicle detection (YOLO, run on Colab T4)**: [notebook.ipynb](part_a_vehicle_detection/notebook.ipynb)

- Charts: [Confusion matrix test](part_a_vehicle_detection/outputs/confusion_matrix_test.png) · [Converted labels check](part_a_vehicle_detection/outputs/converted_labels_check.png) · [Ground truth vs prediction](part_a_vehicle_detection/outputs/ground_truth_vs_prediction.png) · [Inference samples](part_a_vehicle_detection/outputs/inference_samples.png) · [Label statistics](part_a_vehicle_detection/outputs/label_statistics.png) · [Test ap per class](part_a_vehicle_detection/outputs/test_ap_per_class.png) · [Training curves](part_a_vehicle_detection/outputs/training_curves.png)
- [architecture_comparison.csv](part_a_vehicle_detection/outputs/architecture_comparison.csv): YOLOv8n vs YOLOv8s vs YOLO11s validation scores
- [summary.json](part_a_vehicle_detection/outputs/summary.json): Key numbers from the notebook run
- [test_metrics.json](part_a_vehicle_detection/outputs/test_metrics.json): Overall test precision, recall, mAP
- [test_metrics_per_class.csv](part_a_vehicle_detection/outputs/test_metrics_per_class.csv): AP, precision and recall for each class

**Part B: Tesla deaths & Autopilot analysis**: [notebook.ipynb](part_b_tesla_analysis/notebook.ipynb)

- Charts: [Death event aspects](part_b_tesla_analysis/outputs/death_event_aspects.png) · [Deaths by group per year](part_b_tesla_analysis/outputs/deaths_by_group_per_year.png) · [Events by country state](part_b_tesla_analysis/outputs/events_by_country_state.png) · [Events by model](part_b_tesla_analysis/outputs/events_by_model.png) · [Events by weekday](part_b_tesla_analysis/outputs/events_by_weekday.png) · [Events over time](part_b_tesla_analysis/outputs/events_over_time.png) · [Events per year country state](part_b_tesla_analysis/outputs/events_per_year_country_state.png) · [Verified autopilot deaths](part_b_tesla_analysis/outputs/verified_autopilot_deaths.png)
- [tesla_deaths_clean.csv](part_b_tesla_analysis/outputs/tesla_deaths_clean.csv): Cleaned Tesla deaths table (294 events)

### Live app
YOLOv8s vehicle detector + Tesla dashboard: **https://ihfc-capstone1-autodriving.streamlit.app**

| File | Purpose |
|---|---|
| [app/streamlit_app.py](app/streamlit_app.py) | The Streamlit app |
| [app/requirements.txt](app/requirements.txt) | Pinned package versions used on Streamlit Cloud |
| [app/assets/yolov8s_vehicles_best.pt](app/assets/yolov8s_vehicles_best.pt) | Trained YOLOv8s weights (22 MB) |
| [app/assets/tesla_deaths_clean.csv](app/assets/tesla_deaths_clean.csv) | Data for the Tesla dashboard |

### Images
[Flowchart partA original](images/flowchart_partA_original.png) · [Flowchart partB original](images/flowchart_partB_original.png)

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
