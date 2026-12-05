# TubeGrabber

**Geometry-guided RGB-D perception for robotic test-tube manipulation**

A tube can hide the opening it occupies, but the four outer corners still locate the rack. TubeGrabber uses those corners and the rack’s measured dimensions to reconstruct all 12 slot centres. A wrist-mounted RealSense D435 observes the tube cap separately, giving the RealMan arm a grasp point on the cap and a placement point in the rack.

[Watch the 36-second demo](https://www.bilibili.com/video/BV1Ce8L6FEoB/) · [Technical report](docs/TECHNICAL_REPORT.md) · [Results](#experimental-results) · [Run the example](#run-the-position-example)

[![Synchronised views of the RealMan arm and wrist camera as an orange-capped tube moves between two rack slots. Open the full recording on Bilibili.](docs/figures/transfer-demo.webp)](https://www.bilibili.com/video/BV1Ce8L6FEoB/)

*Same-rack transfer at 4× speed. In the wrist view, the orange cap starts near the middle of the lower row and finishes near the left of the upper row.*

## From pixels to grasp and placement targets

The rack and the cap supply different measurements. Four ordered corners give the rack pose through planar Perspective-n-Point (PnP). The known 2 × 6 layout then fixes every slot in 3D, even when its opening is hidden. For the cap, the centre of a detection gives a viewing direction and aligned depth gives the distance along the camera’s optical axis. Hand–eye calibration and the arm’s flange pose bring both targets into the robot base frame.

![The rack branch uses four corners and planar PnP to reconstruct slot centres. The cap branch uses a detection and aligned depth. Both branches transform their targets from the wrist camera to the robot base.](docs/figures/perception-architecture.svg)

### Two ways to locate the rack

| Route | How it recovers the slots | Implementation |
| --- | --- | --- |
| **Four-corner position estimation** | The research pipeline uses YOLO Pose for the ordered corners. The CPU example accepts four pixel coordinates directly, solves the metric rack pose and transforms all 12 modelled centres into camera coordinates. | [PnP solver](tube_grabber/vision/position.py) · [Worked example](examples/reconstruct_slots.py) |
| **Screw detection in the application** | Four screw detections locate the rack and a white mark identifies its orientation. A homography projects the calibrated grid into the image. Each slot’s viewing ray meets a plane fitted to the depth data. | [Rack landmarks](tube_grabber/vision/rack_pose.py) · [Observation pipeline](tube_grabber/vision/pose_pipeline.py) |

The same-rack workflow checks which slots are occupied before planning the move. After release, it scans again to verify that the source is empty, the destination is occupied and the other slots retain their states. [Transfer workflow](tube_grabber/workflow/manipulation.py)

## Experimental results

| Measurement | Result | Evaluation |
| --- | ---: | --- |
| Mean 3D localisation error | **4.7 ± 1.0 mm** | 72 measurements across 12 slots |
| Rack keypoints · YOLO Pose | **0.972 mAP50** | Four rack corners |
| Tube caps · YOLO Detect | **0.968 mAP50** | Cap bounding boxes |
| Same-rack placement | **35/50 (70%)** | Independent placement-stage trials |
| Operator-assisted inter-rack placement | **25/50 (50%)** | Independent placement-stage trials with target-rack re-observation |

The project poster reports each manipulation stage separately. The [experimental breakdown](docs/TECHNICAL_REPORT.md#5-experimental-results) includes slot-wise errors and the counts for rack pose, tube localisation, grasp and placement.

## Run the position example

From a checkout of the repository, use Python 3.10 or later. The example runs on a CPU with the base dependencies and four synthetic corner observations.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m examples.reconstruct_slots
```

The example prints the rack-to-camera transform, the corner reprojection error and all 12 slot coordinates. The first and last slots provide a quick check of the depth axis.

| Slot | Camera X (mm) | Camera Y (mm) | Camera Z (mm) |
| --- | ---: | ---: | ---: |
| R1C1 | −72.00 | −14.84 | 508.75 |
| R2C6 | 72.00 | 15.47 | 526.25 |

## Documentation

| Resource | What you’ll find |
| --- | --- |
| [Technical report](docs/TECHNICAL_REPORT.md) · [PDF](docs/TECHNICAL_REPORT.pdf) | PnP derivation, coordinate frames, illustrated geometry and experimental results |
| [Runtime architecture](docs/ARCHITECTURE.md) | How rack observation, occupancy checks, motion planning and verification fit together |
| [Usage guide](docs/USAGE.md) | Offline checks, simulated transfer planning and hardware configuration |
| [Model weights](models/README.md) | Detector filenames, class mappings and how to check the local setup |
