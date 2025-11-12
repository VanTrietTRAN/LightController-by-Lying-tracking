import smbus
import time

DEVICE = 0x23
ONE_TIME_HIGH_RES_MODE_1 = 0x20
bus = smbus.SMBus(1)

def readLight(addr=DEVICE):
    try:
        data = bus.read_i2c_block_data(addr, ONE_TIME_HIGH_RES_MODE_1)
        return (data[1] + (256 * data[0])) / 1.2
    except IOError:
        print("I2C read error.")
        return None
