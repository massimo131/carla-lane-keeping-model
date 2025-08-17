import carla
import time
import os
import csv
import numpy as np
from PIL import Image

# CONFIG
SAVE_DIR = "images"
LABELS_FILE = "labels.csv"
CAMERA_RES_X = 640
CAMERA_RES_Y = 480
RESIZED_X = 200
RESIZED_Y = 66
MAX_FRAMES = 5000000
WARMUP_FRAMES = 30
MAP_NAME = 'Town03'

# Setup
os.makedirs(SAVE_DIR, exist_ok=True)
csv_file = open(LABELS_FILE, mode='w', newline='')
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["filename", "steering"])

# Connect to CARLA
client = carla.Client('localhost', 2000)
client.set_timeout(10.0)

# Load Town03
world = client.load_world(MAP_NAME)
time.sleep(2.0)

blueprint_library = world.get_blueprint_library()
map = world.get_map()

# Spawn vehicle
spawn_points = map.get_spawn_points()
spawn_point = spawn_points[40]
vehicle_bp = blueprint_library.filter('vehicle.tesla.model3')[0]
vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)

# Traffic Manager Settings
tm = client.get_trafficmanager()
tm.ignore_lights_percentage(vehicle, 100.0)
tm.auto_lane_change(vehicle, False)
tm.distance_to_leading_vehicle(vehicle, 1.0)
tm.set_desired_speed(vehicle, 20.0)


vehicle.set_autopilot(True, tm.get_port())
print(f"🚗 Vehicle spawned at: {spawn_point.location}")

# Force all traffic lights to green
for actor in world.get_actors().filter('traffic.traffic_light'):
    actor.set_state(carla.TrafficLightState.Green)
    actor.set_green_time(9999)
    actor.freeze(True)
print("🚦 All traffic lights forced to green.")

# Attach camera
camera_bp = blueprint_library.find('sensor.camera.rgb')
camera_bp.set_attribute('image_size_x', str(CAMERA_RES_X))
camera_bp.set_attribute('image_size_y', str(CAMERA_RES_Y))
camera_bp.set_attribute('fov', '110')
camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle)

# IMAGE SAVE CALLBACK
frame_count = 0

def save_image(image):
    global frame_count

    if frame_count < WARMUP_FRAMES:
        frame_count += 1
        return

    if frame_count >= MAX_FRAMES + WARMUP_FRAMES:
        camera.stop()
        vehicle.destroy()
        csv_file.close()
        print("✅ Data collection complete.")
        return

    image.convert(carla.ColorConverter.Raw)
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))[:, :, :3]

    img_resized = Image.fromarray(array).resize((RESIZED_X, RESIZED_Y))
    filename = f"frame_{frame_count - WARMUP_FRAMES:05d}.png"
    filepath = os.path.join(SAVE_DIR, filename)
    img_resized.save(filepath)

    control = vehicle.get_control()
    csv_writer.writerow([filename, control.steer])
    print(f"[{frame_count - WARMUP_FRAMES}] Saved {filename} | Steer: {control.steer:.3f}")

    frame_count += 1

# Start streaming
time.sleep(2)
camera.listen(lambda image: save_image(image))

print("Recording in Town03... Press Ctrl+C to stop.")
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("Interrupted by user.")
finally:
    camera.stop()
    vehicle.destroy()
    csv_file.close()
    print("Cleaned up.")