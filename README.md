# TubeGrabber

**Geometry-guided RGB-D perception for robotic test-tube manipulation**  
Xi’an Jiaotong-Liverpool University · Summer Undergraduate Research Fellowship · SURF-2026-0293  
Supervisor · Yaran Chen

A tube can hide the opening it occupies. TubeGrabber locates the rack as a whole and uses its known 2 × 6 layout to recover all twelve slot centres. A wrist-mounted RealSense D435 measures the tube cap separately. Together, the slot and cap estimates give the RealMan arm a placement target and a grasp target in the same coordinate frame.

![The experimental arm and two wrist-camera views showing the orange-capped tube before and after transfer](docs/figures/transfer-sequence.jpg)

[Technical report (Markdown)](docs/TECHNICAL_REPORT.md) · [Illustrated PDF](docs/TECHNICAL_REPORT.pdf) · [Run the four-corner example](examples/reconstruct_slots.py) · [Browse the runtime architecture](docs/ARCHITECTURE.md)

## Two ways to locate the rack

| Route | How it obtains the slot centres | Start here |
|---|---|---|
| **Position estimation · SURF method** | Four ordered rack corners and measured rack dimensions constrain a planar PnP pose. The pose places all twelve modelled slot centres in camera coordinates, including occupied slots. | [PnP geometry](tube_grabber/vision/position.py) |
| **Screw detection · application runtime** | Four screw detections and a white orientation mark identify the rack. Calibrated slot pixels are projected onto a plane fitted to the depth measurements. Multi-frame cap observations determine occupancy. | [Rack observation pipeline](tube_grabber/vision/pose_pipeline.py) |

The project poster reports a mean 3D localisation error of **4.7 ± 1.0 mm** across 72 measurements. In independent placement-stage trials, **35/50** same-rack attempts and **25/50** operator-assisted inter-rack attempts succeeded. The report gives the experimental breakdown and identifies the code behind each route.

## Reproduce the geometry

Run these commands from the repository root with Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m examples.reconstruct_slots
```

The example takes four fixed pixel observations from a synthetic tilted rack and prints the estimated transform and twelve 3D slot centres in millimetres. The first and last slot depths are **508.75 mm** and **526.25 mm**. It runs on a CPU using the base dependencies.

```bash
python -m compileall -q tube_grabber tools examples tests
python -m unittest discover -s tests -v
python -m tube_grabber --help
```

## Repository guide

| Path | Contents |
|---|---|
| [Technical report](docs/TECHNICAL_REPORT.md) | System diagram, pose geometry, coordinate frames, evaluation and source history |
| [Vision](tube_grabber/vision/) | PnP, rack landmarks, depth sampling, plane fitting and cap-to-slot matching |
| [Workflow](tube_grabber/workflow/) and [motion](tube_grabber/motion/) | Observation, occupancy checks, waypoint planning and post-placement verification |
| [Hardware](tube_grabber/hardware/) and [configuration](config/) | Camera, arm and gripper adapters, hand–eye transform and rack calibration |
| [Operator guide](docs/USAGE.md) and [model contract](docs/MODEL_CONTRACT.md) | Lab commands, model labels, device dependencies and calibration procedure |
