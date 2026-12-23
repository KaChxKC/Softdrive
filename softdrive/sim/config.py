"""All simulator settings in one place. Distances in metres, time in seconds."""

CAR_WIDTH = 2.0
ROAD_WIDTH = 10.0          # about 5 car widths
SENSOR_RANGE = 30.0        # about 3 road widths
SENSOR_ANGLES_DEG = (-90, -45, -20, 0, 20, 45, 90)   # relative to heading; positive = left

WHEELBASE = 2.5
MAX_STEER_DEG = 30.0
MAX_SPEED = 20.0           # m/s
ACCEL = 6.0                # m/s^2 at full throttle
BRAKE = 10.0               # m/s^2 at full brake (throttle = -1)
DRAG = 0.1                 # 1/s, speed lost per second as a fraction of speed

DT = 0.05                  # 20 steps per second
MAX_STEPS = 2000           # 100 s of simulated time

TRACK_SPACING = 2.0        # centre-line points are resampled to this spacing
