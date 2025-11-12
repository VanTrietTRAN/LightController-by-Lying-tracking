import smbus
import time
import RPi.GPIO as GPIO

DEVICE = 0x23
ONE_TIME_HIGH_RES_MODE_1 = 0x20
bus = smbus.SMBus(1)

LED_PIN = 18
GPIO.setwarnings(False)
GPIO.setmode(GPIO.BCM)
GPIO.setup(LED_PIN, GPIO.OUT)
pwm = GPIO.PWM(LED_PIN, 1000)
pwm.start(0)

previous_brightness = None  # Biến lưu độ sáng trước đó
THRESHOLD_DIFF = 10         # Ngưỡng thay đổi độ sáng cho phép
DELAY_TIME = 2              # Thời gian trễ giữa các lần đọc cảm biến (giây)
default_brightness = 100

def convertToNumber(data):
    return (data[1] + (256 * data[0])) / 1.2

def readLight(addr=DEVICE):
    try:
        data = bus.read_i2c_block_data(addr, ONE_TIME_HIGH_RES_MODE_1)
        return convertToNumber(data)
    except IOError as e:
        print("I2C read error: {e}")
        return None

def calculate_brightness(light_level):
    if light_level < 200:
        return 100  # Maximum brightness
    elif 500 < light_level < 1000:
        return 20
    elif light_level > 1000:
        return 0
    else:
        return int(100 - ((light_level - 200) / (500 - 200)) * 90)

def control_light(light_level):
    global previous_brightness
    if light_level is None:
        return 0, 0

    brightness = calculate_brightness(light_level)

    # Chỉ thay đổi độ sáng nếu chênh lệch vượt ngưỡng THRESHOLD_DIFF
    if previous_brightness is None or abs(brightness - previous_brightness) >= THRESHOLD_DIFF:
        pwm.ChangeDutyCycle(brightness)
        previous_brightness = brightness  # Cập nhật độ sáng hiện tại
    else:
        brightness = previous_brightness  # Giữ nguyên độ sáng nếu chênh lệch không đáng kể

    return light_level, brightness

def bh1750if(sensor_enabled):
    if sensor_enabled:
        light_level = readLight()
        light_level, brightness = control_light(light_level)
        time.sleep(DELAY_TIME)  # Thêm thời gian trễ để hạn chế cập nhật nhanh
        return light_level, brightness
    else:
        return 0, 0

def setPiLedState(state):
    global previous_brightness
    if state:
        initialize_gpio()
        pwm.ChangeDutyCycle(default_brightness)  # Đặt độ sáng ban đầu khi bật lại
        previous_brightness = default_brightness  # Đặt giá trị ban đầu cho kiểm tra ngưỡng
    else:
        pwm.ChangeDutyCycle(0)
        GPIO.output(LED_PIN, GPIO.LOW)
        previous_brightness = None  # Reset khi tắt để tránh ảnh hưởng lần bật sau

def initialize_gpio():
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(LED_PIN, GPIO.OUT)

def enable_sensor():
    pass

def disable_sensor():
    pwm.ChangeDutyCycle(0)
    GPIO.cleanup()
