# Geometry-Guided RGB-D Perception for Robotic Test-Tube Manipulation

**SURF-2026-0293** · Xi’an Jiaotong-Liverpool University · School of Advanced Technology  
Summer Undergraduate Research Fellowship · Supervisor · Yaran Chen

## Research question

**How can a robot place a tube in a known slot when an occupied rack hides many of its openings?** The four outer corners remain useful even when individual holes disappear. They locate a rigid object with twelve known slot positions. The cap is a different measurement problem: its image gives a direction from the camera, while aligned depth supplies distance along that direction. Both measurements must reach the same robot frame before the gripper can use them.

The project poster reports **4.7 ± 1.0 mm** mean 3D localisation error across 72 measurements. The strongest difference between transfer conditions appeared in the placement stage: 35 of 50 same-rack attempts succeeded, compared with 25 of 50 operator-assisted inter-rack attempts.

## 1. System architecture

![System architecture. Rack corners and a physical layout produce twelve slot points. A cap detection and local depth give a cap point. Both pass through the eye-in-hand transform.](figures/perception-architecture.svg)

*Figure 1. The research method presented on the SURF poster. The rack branch estimates a rigid pose from colour landmarks. The tube branch also uses depth. Each produces a point in the wrist-camera frame before the shared hand–eye transformation.*

The D435 is mounted on the wrist of a RealMan dual-arm platform. Moving the arm changes both what the camera sees and the camera’s pose relative to the base. Consequently, converting a point from one observation requires the end-effector pose for that observation. The parallel gripper uses the cap as a grasp reference and a slot centre as a placement reference.

In the application, the camera adapter returns aligned images and intrinsics. The vision layer combines these with the flange pose and emits a `RackObservation` containing twelve addressed slots. The workflow checks source and destination occupancy before passing their coordinates to the motion planner. Only the hardware adapters translate the resulting commands into SDK calls. [Module boundaries](ARCHITECTURE.md)

## 2. Position estimation from four rack corners

### Establish the correspondences

Define K0 as the rack origin, K0→K1 as its length direction, and K0→K3 as its width direction. For physical length $L$ and width $W$, the four model points in order are $(0,0,0)$, $(L,0,0)$, $(L,W,0)$ and $(0,W,0)$. Their image measurements must identify those same four physical corners. Rotating the labels around the rectangle can give a small projection error while reversing slot identities. Identifying physical K0 resolves that ambiguity.

### Estimate the rack pose

Let $P_i$ be a model corner, $u_i$ its measured pixel, and $\pi_{K,D}$ the camera projection with intrinsics $K$ and distortion coefficients $D$. The solver estimates rotation $R$ and translation $t$ by minimising the discrepancy between the four projected and observed corners.

$$
(\hat R,\hat t)=\underset{R,t}{\arg\min}\;\sum_{i=0}^{3}
\left\|u_i-\pi_{K,D}(RP_i+t)\right\|_2^2 .
$$

The known rack dimensions set the metric scale. The reference implementation uses OpenCV’s iterative planar PnP solver, converts the rotation vector into a rotation matrix and reprojects the corners to report an RMS residual in pixels. The transform maps rack-frame coordinates into the camera frame. Translations and reconstructed positions use millimetres. [Position implementation](../tube_grabber/vision/position.py) · [OpenCV PnP reference](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)

### Recover slots, including the occluded ones

For zero-based row $r$ and column $c$, let $(x_0,y_0)$ locate the first slot and let $d_x,d_y$ denote the column and row spacing. The corresponding slot point is

$$
p_{\mathrm{Slot}}^{\mathrm{Rack}}(r,c)
= [\,x_0+c\,d_x,\ y_0+r\,d_y,\ 0\,]^T,
\quad r\in\{0,1\},\quad c\in\{0,\ldots,5\}.
$$

The code represents the regular grid by its first and last normalised slot centres. Interpolation produces the same offsets and pitches. Multiplying by $L$ and $W$ puts each centre in millimetres before applying the rack pose. This recovers the **location** of an opening even when a tube covers it. Whether that opening is **occupied** is a separate cap observation. [Slot-grid implementation](../tube_grabber/vision/rack_calibration.py)

![Four measured rack corners and twelve reconstructed slot centres in the image, with a side view showing the two row depths.](figures/pnp-slot-reconstruction.png)

*Figure 2. Reconstruction from the synthetic example in Section 6. The squares are the four input pixels. The crosses show the twelve calculated slot centres projected back into the image. Viewed along camera X, all six centres in each row coincide. The 35 mm row spacing on the tilted rack produces a 17.50 mm difference in optical depth.*

## 3. Tube caps and coordinate frames

The poster’s tube branch uses YOLO Detect to locate a cap. Pixels near its rim can mix the surface of the cap and the background, so depth is sampled near the centre of the box. For a distortion-corrected pixel $(u,v)$ and optical-axis depth $z$, the camera-frame point is $p_{\mathrm{Cap}}^{\mathrm{Camera}}=zK^{-1}[u,v,1]^T$.

Write $T_{A\leftarrow B}$ for a transform from frame $B$ into frame $A$, and $\tilde p$ for a homogeneous point. The wrist calibration fixes $T_{\mathrm{End}\leftarrow\mathrm{Camera}}$. The robot supplies the changing flange pose $T_{\mathrm{Base}\leftarrow\mathrm{End}}$. The two targets follow different chains:

| Target | Transformation into the robot base |
|---|---|
| Slot for placement | $\tilde p^{\mathrm{Base}}_{\mathrm{Slot}}=T_{\mathrm{Base}\leftarrow\mathrm{End}}\,T_{\mathrm{End}\leftarrow\mathrm{Camera}}\,T_{\mathrm{Camera}\leftarrow\mathrm{Rack}}\,\tilde p^{\mathrm{Rack}}_{\mathrm{Slot}}$ |
| Cap for grasping | $\tilde p^{\mathrm{Base}}_{\mathrm{Cap}}=T_{\mathrm{Base}\leftarrow\mathrm{End}}\,T_{\mathrm{End}\leftarrow\mathrm{Camera}}\,\tilde p^{\mathrm{Camera}}_{\mathrm{Cap}}$ |

The runtime calls these frames `base_right`, `end_right` and `camera_rightwrist`. Its geometry module composes the hand–eye transform with the flange pose. Tool-centre offsets enter later during motion planning. [Coordinate transforms](../tube_grabber/vision/geometry.py) · [Motion planner](../tube_grabber/motion/planner.py)

## 4. How the research and runtime implementations relate

| Source | Rack landmarks | How the source obtains 3D geometry |
|---|---|---|
| **SURF poster and position example** | Four ordered outer rack corners. The poster obtains them with YOLO Pose. | Planar PnP recovers a metric rack pose. The example accepts corner pixels directly and reconstructs the 2 × 6 slot grid. |
| **Historical YOLO Pose revision** | One rack instance has eight labelled points: four outer corners and four nearby screw landmarks. A red mark identifies physical K0. | The checked-in observer projects a calibrated slot grid and intersects its image rays with a fitted depth plane. [Keypoint contract](https://github.com/TianenZhou/tubeGrabber/blob/a5b4f1fba8d7c7e21382d6d518cd919f362f7a99/training/RACK_POSE_CONTRACT.md) · [Historical observer](https://github.com/TianenZhou/tubeGrabber/blob/a5b4f1fba8d7c7e21382d6d518cd919f362f7a99/tube_grabber/vision/pose_pipeline.py) |
| **Application runtime** | Four screw-box centres from `screw.pt`. A separate white mark identifies K0, and the long edge identifies the K1 direction. | A homography places the calibrated first-to-last slot grid in the current image. Rays through those pixels intersect the measured rack plane. [Runtime assembly](../tube_grabber/app.py) · [Rack landmarks](../tube_grabber/vision/rack_pose.py) |

The local SURF prototype contains an iterative `solvePnP` stage fed by corners extracted from a rack mask. The position example adapts that geometric stage to the repository’s millimetre convention. Its input boundary is the four ordered pixels, so the same calculation can be examined independently of how the corners were obtained. The current application uses the screw detector for rack observation. [Upstream snapshot at `4dbf1c7`](https://github.com/TianenZhou/tubeGrabber/tree/4dbf1c750849b2dc5c54c76313426afc811a4410)

### From screw detections to a grasp target

![An annotated wrist-camera frame identifies four screw centres and slot R1C3. A side-view schematic shows the corresponding pixel ray meeting the fitted rack plane.](figures/screw-ray-plane.png)

*Figure 3. The white mark beside the lower-right screw identifies K0 in this frame. For this illustration, the four screw centres were marked by hand on the demonstration still, then the stored rack calibration was used to project R1C3. The right panel illustrates the ray–plane calculation; the recording supplies the colour frame only.*

1. **Orient the rack.** Exactly four screw boxes must form a plausible convex quadrilateral. The white marker resolves the physical corner identity. The observer filters inconsistent corner detections across a 12-frame window and requires at least five inlier frames.
2. **Find the rack surface.** The observer excludes screw neighbourhoods, cap boxes and a margin around the rack boundary before fitting a plane to valid depth samples with RANSAC. A calibrated pixel ray intersects this plane at each slot. A tilted rack can therefore give different base-frame heights in the two rows.
3. **Measure and constrain the cap.** Cap detections are matched one-to-one with slots. The runtime takes the median valid depth in a 7 × 7 centre window and checks the measured cap height against the expected seated height. For a matched cap with no valid local depth, it uses the configured seated height. The final seated-cap target lies above the slot centre along the plane normal.
4. **Verify the transfer.** The same-rack workflow scans again before motion and rebuilds the plan. After release it returns to the observation pose and checks that the source is empty, the destination is occupied and other slots retain their states. The inter-rack experiment on the poster involved operator relocation and a fresh target-rack observation.

[Runtime observation pipeline](../tube_grabber/vision/pose_pipeline.py) · [Depth sampler](../tube_grabber/vision/depth.py) · [Rack plane fit](../tube_grabber/vision/plane.py) · [Transfer workflow](../tube_grabber/workflow/manipulation.py)

## 5. Experimental results

The following values come from the SURF poster. The perception scores, physical position errors and stage success rates describe three different measurements.

### Perception and localisation

| Model output | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| Rack keypoints · YOLO Pose (P) | 0.962 | 0.941 | 0.972 | 0.793 |
| Tube-cap boxes · YOLO Detect (B) | 0.951 | 0.936 | 0.968 | 0.812 |

The poster reports 72 localisation measurements across the twelve slots and an overall mean error of **4.7 ± 1.0 mm**. The centre columns had the lowest regional mean, **3.6 mm**, compared with **5.1 mm** on the left and **5.4 mm** on the right. The ± values follow the poster’s notation.

![The poster’s slot-level heatmap and region boxplots. The smallest slot mean is 3.4 mm at R2C3 and the largest is 6.1 mm at R1C6.](figures/localization-error.png)

*Figure 4. Slot-wise mean 3D localisation error and its distribution by rack region. Source: SURF project poster, 3D Localization Error panel. Each heatmap value is in millimetres.*

### Independent manipulation stages

| Stage | Same rack | Operator-assisted inter-rack |
|---|---:|---:|
| Valid rack pose | 44/50 · 88% | 43/50 · 86% |
| Tube localised in 3D | 49/50 · 98% | 47/50 · 94% |
| Grasp completed | 39/50 · 78% | 30/50 · 60% |
| Placement completed | 35/50 · 70% | 25/50 · 50% |

Each stage had its own 50 trials per condition. The placement-stage difference is **20 percentage points**, or ten placements in fifty attempts. These counts support a stage-by-stage comparison. Establishing a cause for the placement gap would require trial-level observations about approaches, contact and release.

![The arm and rack, followed by wrist-camera images showing the change in tube location after a transfer](figures/transfer-sequence.jpg)

*Figure 5. Frames from the project demonstration. The orange cap moves from the lower row near the centre to the upper row toward the left. The timestamps refer to the source recording.*

## 6. Reproducing the position calculation

Run `python -m examples.reconstruct_slots` from the repository root after installing the base package. The example specifies an ideal 180 × 70 mm rack tilted by 30° about camera X, with K0 at $(−90,−30,500)$ mm. Four fixed image observations are the solver input. The following two rows let the reader check units, depth direction and slot indexing.

| Example slot | Camera X (mm) | Camera Y (mm) | Camera Z (mm) |
|---|---:|---:|---:|
| R1C1 | −72.00 | −14.84 | 508.75 |
| R2C6 | 72.00 | 15.47 | 526.25 |

A second, synthetic test uses a tilted rack with lens distortion and checks all twelve recovered centres against known 3D points. The physical accuracy figures in Section 5 come from the project experiments. [Runnable example](../examples/reconstruct_slots.py) · [Position tests](../tests/test_position.py)
