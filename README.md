# Bike-Lane Safety Monitor — cyclist counts, encroachment alerts, close-pass flags

One street camera in, a live bike-lane safety board out:

- **Road users** — YOLOv8n detection (OpenCV DNN — no
  torch/ultralytics needed at run time) every 3rd frame for
  person, bicycle, car, motorcycle, bus and truck, centroid
  tracking with persistent IDs, a foot-point dot at the bottom
  centre of every box.
- **Bike-lane zone** — an operator-defined polygon drawn over
  the lane (frame fractions, `--lane-zone` to recalibrate).
- **Cyclist count** — bicycle tracks counted live and in total,
  with a direction label per track (left / right / toward /
  away, from net image movement and box-size change).
- **Encroachment alert** — a car, bus or truck whose foot point
  stays inside the lane zone for at least 1 second fires an
  ENCROACHMENT event and turns the board red while it lasts.
  One event per continuous episode.
- **Close-pass flag** — a vehicle box within a configurable
  pixel gap (`--close-gap`, default 60 px) of a bicycle box
  fires a CLOSE PASS event, once per vehicle/cyclist pair
  episode.
- **Event log + summary** written next to the output video as
  `<output>_events.log` / `<output>_summary.txt`.

## Honest framing

- **The zone test and the pixel gap are image measurements, not
  surveyed road distances.** 60 px near the camera is a far
  smaller real gap than 60 px at the far end of the street.
  This is a monitoring aid, not an evidence-grade or legal
  measurement.
- **A fixed camera is assumed.** If the camera moves, the zone
  stops lining up with the painted lane and must be
  recalibrated. The demo clip's camera follows the cyclists, so
  the zone there is an operator-defined strip along the road
  edge where they ride (over the green-painted lane visible in
  the foreground), not a surveyed lane boundary.
- **Direction is image direction.** Toward/away is read from
  box-size change and left/right from net horizontal movement;
  a moving camera distorts both (in the demo one rider reads
  "toward" because the following camera closes on them, even
  though both riders travel away down the street).
- Track counts are track segments, not distinct people: a
  cyclist missed for over ~1 s gets a new ID. YOLOv8n also
  drops the bicycle box on some frames while keeping the rider
  (see the demo counters) — nothing is invented between
  detections; held boxes bridge misses for up to 1.2 s.

## Demo (real footage)

`bike-lane-safety-monitor-demo.mp4` — real free-license stock
footage, **"Bike ride as a couple through the streets of a
city"** (Mixkit video 41884, downloaded fresh for this project,
never used by any earlier one). Two cyclists ride away down a
cobbled city street in the right-hand lane strip while cars
stay on the left of the street, 10.0 s looped to 30 s (loops at
10 s / 20 s, logged; tracks reset at each wrap). H.264 copy in
`../project-demos/linkedin-h264/` (codec-verified h264, yuv420p,
faststart).

Measured on the demo (see
`bike-lane-safety-monitor-demo_summary.txt` for exact
counters): 900 frames, 300 detection rounds, detections —
bicycle 225, person 285, car 420, motorcycle/bus/truck 0;
6 cyclist track segments (the same two riders three times
through the loop), peak 2 cyclists, directions toward 3 /
away 3 (see the moving-camera note above), 9 vehicle tracks,
**0 encroachments and 0 close passes** — correctly quiet,
because in this clip no vehicle enters the lane strip or comes
near the riders. Frames inspected at 5 s, 15 s and 25 s: both
riders boxed inside the lane zone, cars boxed outside it,
board live, no label overflow.

## Simulation (internal logic check only — NOT the demo)

`--simulate` renders a street with a green bike lane, a cyclist
riding left-to-right and a faster car that veers into the lane,
stays there, passes close to the cyclist, then returns to its
lane (15 s cycle). The sim detector finds the figures from
rendered pixels with colour masks — the tracker, zone and
alert logic are the exact same code as real mode, and the
detector never reads the simulation's ground truth. This is
where the two alerts the real clip does not contain are
verified. Verified 11 Dec 2026: 900 frames, 300 rounds,
detections bicycle 300 / person 300 / car 198, 2 cyclist
tracks (one per cycle; peak reads 2 at the cycle wrap while the
held track overlaps its replacement), directions right 2,
**2 encroachments** (5.2 s, 20.2 s) and **2 close passes**
(3.2 s, 18.2 s, smallest flagged gap 57 px), each encroachment
ending cleanly when the car leaves the lane.

## Run it (Windows CMD)

```cmd
pip install -r requirements.txt
python bike_lane_safety_monitor.py
python bike_lane_safety_monitor.py --source pick
python bike_lane_safety_monitor.py --source 0
python bike_lane_safety_monitor.py --source street.mp4 --loop --out demo.mp4
python bike_lane_safety_monitor.py --simulate --out sim.mp4
python bike_lane_safety_monitor.py --source street.mp4 ^
    --lane-zone "0.28,0.36;0.60,0.36;1.0,1.0;0.42,1.0" --close-gap 80
```

Press **Q** to quit. Options: `--duration` (default 30 s),
`--loop`, `--no-display`, `--out` (default `output.mp4`),
`--conf`, `--model`, `--lane-zone`, `--close-gap`.

`yolov8n.onnx` is included; if it is missing the script tries a
one-time Ultralytics export.

## Stack

Python, OpenCV (DNN + polygon tests), NumPy, YOLOv8n (ONNX).

Author: Abdul Hanan
