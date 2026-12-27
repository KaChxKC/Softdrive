"""All simulator settings in one place. Distances in metres, time in seconds."""

CAR_WIDTH = 2.0
ROAD_WIDTH = 10.0          # about 5 car widths
SENSOR_RANGE = 35.0        # just enough: braking from top speed for a tight bend takes about 33 m
SENSOR_ANGLES_DEG = (-90, -45, -20, 0, 20, 45, 90)   # relative to heading; positive = left

WHEELBASE = 2.5
MAX_STEER_DEG = 30.0
MAX_SPEED = 30.0           # m/s (108 km/h)
ACCEL = 6.0                # m/s^2 at full throttle
BRAKE = 10.0               # m/s^2 at full brake (throttle = -1)
DRAG = 0.1                 # 1/s, speed lost per second as a fraction of speed
MAX_LATERAL_ACCEL = 0.8 * 9.81   # tyre grip limit (0.8 g): tightest turn at speed v is v^2 / this

DT = 0.05                  # 20 steps per second
MIN_AVG_SPEED = 5.0        # m/s; time limit = time to drive the laps at this average speed
STALL_TIME = 5.0           # a run also ends if the car makes less than STALL_DISTANCE
STALL_DISTANCE = 5.0       # metres of progress in STALL_TIME seconds (parked, circling or reversing)

TRACK_SPACING = 2.0        # centre-line points are resampled to this spacing
MIN_CURVE_RADIUS = 12.0    # tightest bend allowed on generated, drawn or imported tracks
RANDOM_TRACK_LENGTH = 1200.0   # lap length of generated tracks
