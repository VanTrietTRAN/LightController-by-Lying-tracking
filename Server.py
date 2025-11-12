from flask import Flask, render_template, request, jsonify, send_from_directory
import paho.mqtt.client as mqtt
import threading
import time
import os
import signal
import json
from datetime import datetime
import subprocess
from piUtils import setPiLedState, bh1750if, enable_sensor, disable_sensor, initialize_gpio

app = Flask(__name__)

# Global variables
BROKER = 'localhost'
PORT = 1883
mqtt_client = mqtt.Client()
mqtt_client.connect(BROKER, PORT, 60)
sensor_enabled = False
monitoring_process = None
warning_timer = None
latest_lyding_image = None

# Directory configurations
lyding_IMAGES_DIR = "lyding_posture_images"
WARNINGS_DIR = "warning_history"

# Ensure directories exist
os.makedirs(lyding_IMAGES_DIR, exist_ok=True)
os.makedirs(WARNINGS_DIR, exist_ok=True)

class WarningHistory:
    def __init__(self):
        self.warnings_file = os.path.join(WARNINGS_DIR, "warnings.json")
        self.load_warnings()

    def load_warnings(self):
        try:
            with open(self.warnings_file, 'r') as f:
                self.warnings = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self.warnings = []

    def save_warnings(self):
        with open(self.warnings_file, 'w') as f:
            json.dump(self.warnings, f, indent=2)

    def add_warning(self, image_path, response, timestamp=None):
        if timestamp is None:
            timestamp = datetime.now().isoformat()
        
        warning = {
            'timestamp': timestamp,
            'image_path': image_path,
            'response': response,
            'duration': 20  # Default warning duration in seconds
        }
        self.warnings.append(warning)
        self.save_warnings()

warning_history = WarningHistory()

@app.route('/')
def index():
    return render_template('home.html')

@app.route('/start_monitoring', methods=['POST'])
def start_monitoring():
    global monitoring_process
    try:
        if monitoring_process is None or monitoring_process.poll() is not None:
            # Create a new process group
            cmd = [
                'python3',
                'AI_modified.py',
                '--output_file_path', 'output_live_prediction.mp4',
                '--window_size', '20',
                '--model_path', 'human_activity_recognition_model.h5',
                '--image_height', '64',
                '--image_width', '64',
                '--classes_list', 'lyding, sitting, standing, walking'
            ]
            
            monitoring_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid,  # Create new process group
                universal_newlines=True
            )
            
            # add a short delay to ensure process starts
            time.sleep(1)
            
            # Check if process started successfully
            if monitoring_process.poll() is None:
                return jsonify({
                    'status': 'success',
                    'message': 'Monitoring started'
                })
            else:
                stderr = monitoring_process.stderr.read()
                return jsonify({
                    'status': 'error',
                    'message': f'Failed to start monitoring: {stderr}'
                })
                
        return jsonify({
            'status': 'error',
            'message': 'Monitoring already running'
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Failed to start monitoring: {str(e)}'
        })

@app.route('/stop_monitoring', methods=['POST'])
def stop_monitoring():
    global monitoring_process
    try:
        if monitoring_process and monitoring_process.poll() is None:
            # Kill the entire process group
            os.killpg(os.getpgid(monitoring_process.pid), signal.SIGTERM)
            
            # Wait for process to terminate
            try:
                monitoring_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(monitoring_process.pid), signal.SIGKILL)
            
            monitoring_process = None
            
            # Cleanup any remaining AI.py processes
            cleanup_ai_processes()
            
            return jsonify({
                'status': 'success',
                'message': 'Monitoring stopped'
            })
        return jsonify({
            'status': 'error',
            'message': 'No monitoring process running'
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Error stopping monitoring: {str(e)}'
        })

def cleanup_ai_processes():
    try:
        # Find and kill any remaining AI.py processes
        subprocess.run(["pkill", "-f", "AI_modified.py"])
    except Exception as e:
        print(f"Error cleaning up AI processes: {e}")
        
# Add this route to your Flask application
@app.route('/lyding_images/<path:filename>')
def serve_lyding_image(filename):
    return send_from_directory(lyding_IMAGES_DIR, filename)

@app.route('/check_new_images')
def check_new_images():
    global latest_lyding_image
    try:
        image_files = [f for f in os.listdir(lyding_IMAGES_DIR) if f.endswith('.jpg')]
        if image_files:
            newest_image = max(image_files, key=lambda x: os.path.getctime(os.path.join(lyding_IMAGES_DIR, x)))
            image_path = os.path.join(lyding_IMAGES_DIR, newest_image)
            
            if latest_lyding_image != image_path:
                latest_lyding_image = image_path
                return jsonify({
                    'new_image': True,
                    'image_path': f'/lyding_images/{newest_image}'
                })
        return jsonify({'new_image': False})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/respond_to_warning', methods=['POST'])
def respond_to_warning():
    global warning_timer, latest_lyding_image
    response = request.json.get('response')
    
    if warning_timer:
        warning_timer.cancel()
        warning_timer = None
    
    # Add warning to history
    if latest_lyding_image:
        warning_history.add_warning(
            latest_lyding_image,
            'turned_off' if response == 'yes' else 'dismissed'
        )
    
    if response == 'yes':
        setPiLedState(False)
        return jsonify({'status': 'success', 'message': 'Light turned off'})
    elif response == 'no':
        return jsonify({'status': 'success', 'message': 'Warning dismissed'})
    
    return jsonify({'status': 'error', 'message': 'Invalid response'})

@app.route('/warning_history')
def get_warning_history():
    return jsonify(warning_history.warnings)

@app.route('/get_status')
def get_status():
    light_level, led_brightness = bh1750if(sensor_enabled)
    return jsonify(
        light_level=f"{light_level:.2f} lx" if light_level else "0 lx",
        led_brightness=f"{led_brightness}%"
    )

@app.route('/led/<state>', methods=['POST'])
def setLed(state):
    global sensor_enabled
    if state == '1':
        initialize_gpio()
        setPiLedState(True)
        enable_sensor()
        sensor_enabled = True
    else:
        setPiLedState(False)
        disable_sensor()
        sensor_enabled = False
    return ('', 204)

def cleanup():
    global monitoring_process
    if monitoring_process and monitoring_process.poll() is None:
        try:
            os.killpg(os.getpgid(monitoring_process.pid), signal.SIGTERM)
            monitoring_process.wait(timeout=5)
        except (subprocess.TimeoutExpired, Exception):
            try:
                os.killpg(os.getpgid(monitoring_process.pid), signal.SIGKILL)
            except Exception:
                pass
    cleanup_ai_processes()

if __name__ == '__main__':
    try:
        mqtt_client.loop_start()
        app.run(host='0.0.0.0', port=50100, debug=False)
    finally:
        cleanup()
