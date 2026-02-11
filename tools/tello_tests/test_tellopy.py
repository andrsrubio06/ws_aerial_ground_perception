import argparse
from time import sleep
import tellopy
from tellopy._internal.utils import *

prev_flight_data = None


def handler(event, sender, data, **args):
    global prev_flight_data
    drone = sender
    if event is drone.EVENT_CONNECTED:
        print('connected')
        drone.start_video()
        drone.set_exposure(0)
        drone.set_video_encoder_rate(4)
    elif event is drone.EVENT_FLIGHT_DATA:
        if prev_flight_data != str(data):
            print(data)
            prev_flight_data = str(data)
    elif event is drone.EVENT_TIME:
        print('event="%s" data=%d' % (event.getname(), data[0] + data[1] << 8))
    elif event is drone.EVENT_VIDEO_FRAME:
        pass
    else:
        print('event="%s" data=%s' % (event.getname(), str(data)))


def test():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", default="192.168.10.1")
    parser.add_argument("--takeoff", action="store_true",
                        help="Take off and land during the test.")
    args = parser.parse_args()
    drone = tellopy.Tello()
    drone.tello_addr = (args.ip, 8889)
    print("tello_addr:", drone.tello_addr)
    try:
        # drone.set_loglevel(d.LOG_ALL)
        drone.subscribe(drone.EVENT_CONNECTED, handler)
        # drone.subscribe(drone.EVENT_WIFI, handler)
        # drone.subscribe(drone.EVENT_LIGHT, handler)
        drone.subscribe(drone.EVENT_FLIGHT_DATA, handler)
        # drone.subscribe(drone.EVENT_LOG, handler)
        drone.subscribe(drone.EVENT_TIME, handler)
        drone.subscribe(drone.EVENT_VIDEO_FRAME, handler)

        drone.connect()
        print("connecting...")
        try:
            drone.wait_for_connection(10.0)
        except Exception as ex:
            print('connect failed:', ex)
            return
        print("connected=True")
        if args.takeoff:
            drone.takeoff()
            sleep(5)
        drone.down(50)
        sleep(3)
        drone.up(50)
        sleep(3)
        drone.down(0)
        sleep(2)
        drone.land()
        sleep(5)
    except Exception as ex:
        print(ex)
        show_exception(ex)
    finally:
        drone.quit()
    print('end.')

if __name__ == '__main__':
    test()
