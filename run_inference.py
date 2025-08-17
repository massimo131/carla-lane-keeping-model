import carla
import numpy as np
import tensorflow as tf
from PIL import Image
import time
from collections import deque

# CONFIG
IMG_WIDTH = 200
IMG_HEIGHT = 66
SEQUENCE_LENGTH = 9
MODEL_PATH = 'lane_model_gru_seq9_csv.h5'
BASE_THROTTLE = 0.15
STEERING_CLIP = 0.2
MAP_NAME = 'Town03'

# Load model
print("Loading Model")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

# Connect to CARLA
client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.load_world(MAP_NAME)
blueprint_library = world.get_blueprint_library()

# Spawn vehicle
spawn_points = world.get_map().get_spawn_points()
spawn_point = spawn_points[10]
vehicle_bp = blueprint_library.filter('vehicle.tesla.model3')[0]
vehicle = world.spawn_actor(vehicle_bp, spawn_point)
vehicle.set_autopilot(False) 
print(f"Vehicle spawned at: {spawn_point.location}")

# Force all traffic lights to green
for actor in world.get_actors().filter('traffic.traffic_light'):
    actor.set_state(carla.TrafficLightState.Green)
    actor.set_green_time(9999)
    actor.freeze(True)
print("All traffic lights forced to green.")

# Attach camera
camera_bp = blueprint_library.find('sensor.camera.rgb')
camera_bp.set_attribute('image_size_x', '640')
camera_bp.set_attribute('image_size_y', '480')
camera_bp.set_attribute('fov', '110')
camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))  # Camera position
camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle)

# Frame buffer
frame_buffer = deque(maxlen=SEQUENCE_LENGTH)

# Preprocess single frames
def preprocess(image):
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))[:, :, :3]
    img_resized = Image.fromarray(array).resize((IMG_WIDTH, IMG_HEIGHT))
    img_resized = np.array(img_resized).astype(np.float32) / 255.0
    return img_resized

# Inference callback
def control_vehicle(image):
    global frame_buffer

    processed = preprocess(image)
    frame_buffer.append(processed)

    if len(frame_buffer) < SEQUENCE_LENGTH:
        return

    seq = np.array([list(frame_buffer)])
    prediction = model.predict(seq, verbose=0)
    steer = float(prediction[0][0])
    steer = np.clip(steer, -STEERING_CLIP, STEERING_CLIP)

    # Reduce throttle on curves
    throttle = 0.12 if abs(steer) > 0.1 else BASE_THROTTLE

    control = carla.VehicleControl()
    control.throttle = throttle
    control.steer = steer
    control.brake = 0.0
    vehicle.apply_control(control)
    print(f"Steer: {steer:.3f} | Throttle: {throttle:.2f}")

# Start streaming
time.sleep(2)
camera.listen(lambda image: control_vehicle(image))

print("Inference Running.")
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("Interrupted by user.")
finally:
    camera.stop()
    vehicle.destroy()
    print("Simulation Stopped.")