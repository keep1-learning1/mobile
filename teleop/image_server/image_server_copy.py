import cv2
import zmq
import time
import struct
from collections import deque
import numpy as np
import pyrealsense2 as rs


class RealSenseCamera(object):
    def __init__(self, img_shape, fps, serial_number=None, enable_depth=False) -> None:
        self.img_shape = img_shape
        self.fps = fps
        self.serial_number = serial_number
        self.enable_depth = enable_depth

        align_to = rs.stream.color
        self.align = rs.align(align_to)
        self.init_realsense()

    def init_realsense(self):
        self.pipeline = rs.pipeline()
        config = rs.config()
        if self.serial_number is not None:
            config.enable_device(self.serial_number)

        config.enable_stream(rs.stream.color, self.img_shape[1], self.img_shape[0], rs.format.bgr8, self.fps)

        if self.enable_depth:
            config.enable_stream(rs.stream.depth, self.img_shape[1], self.img_shape[0], rs.format.z16, self.fps)

        profile = self.pipeline.start(config)
        self._device = profile.get_device()
        if self._device is None:
            print('[Image Server] pipe_profile.get_device() is None .')

        self.intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()

    def get_frame(self):
        try:
            frames = self.pipeline.wait_for_frames(1000)
        except Exception:
            return None
        aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()

        if not color_frame:
            return None

        # 🚨 第一步：提取出硬件数据（此时可能是一维长条）
        color_buf = np.asanyarray(color_frame.get_data(), dtype=np.uint8)
        
        # 🚨 核心修复：如果被降维成了一维，强行捏回 480x640x3 的三维图片形状！
        try:
            if color_buf.ndim == 1:
                color_image = color_buf.reshape((self.img_shape[0], self.img_shape[1], 3)).copy()
            else:
                color_image = color_buf.copy()
        except Exception as e:
            print(f"[相机错误] 强行塑形失败！拿到的数据大小: {color_buf.size}")
            return None

        # 深度图同样处理（如果开启了的话）
        if self.enable_depth:
            depth_frame = aligned_frames.get_depth_frame()
            depth_buf = np.asanyarray(depth_frame.get_data(), dtype=np.uint16)
            try:
                if depth_buf.ndim == 1:
                    depth_image = depth_buf.reshape((self.img_shape[0], self.img_shape[1])).copy()
                else:
                    depth_image = depth_buf.copy()
            except:
                depth_image = None
        else:
            depth_image = None
        
        return color_image, depth_image

    def release(self):
        self.pipeline.stop()


class OpenCVCamera():
    def __init__(self, device_id, img_shape, fps):
        self.id = device_id
        self.fps = fps
        self.img_shape = img_shape
        self.cap = cv2.VideoCapture(self.id, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc('M', 'J', 'P', 'G'))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.img_shape[0])
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.img_shape[1])
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        if not self._can_read_frame():
            print(f"[Image Server] Camera {self.id} Error: Failed to initialize.")
            self.release()

    def _can_read_frame(self):
        success, _ = self.cap.read()
        return success

    def release(self):
        self.cap.release()

    def get_frame(self):
        ret, color_image = self.cap.read()
        if not ret:
            return None
        return color_image


class ImageServer:
    def __init__(self, config, port=5555, Unit_Test=False):
        self.fps = config.get('fps', 30)
        self.head_camera_type = config.get('head_camera_type', 'opencv')
        self.head_image_shape = config.get('head_camera_image_shape', [480, 640])
        self.head_camera_id_numbers = config.get('head_camera_id_numbers', [0])

        self.wrist_camera_type = config.get('wrist_camera_type', None)
        self.wrist_image_shape = config.get('wrist_camera_image_shape', [480, 640])
        self.wrist_camera_id_numbers = config.get('wrist_camera_id_numbers', None)

        self.port = port
        self.Unit_Test = Unit_Test
        self.running = True

        self.head_cameras = []
        if self.head_camera_type == 'opencv':
            for device_id in self.head_camera_id_numbers:
                self.head_cameras.append(OpenCVCamera(device_id, self.head_image_shape, self.fps))
        elif self.head_camera_type == 'realsense':
            for serial_number in self.head_camera_id_numbers:
                self.head_cameras.append(RealSenseCamera(self.head_image_shape, self.fps, serial_number))

        self.wrist_cameras = []
        if self.wrist_camera_type and self.wrist_camera_id_numbers:
            if self.wrist_camera_type == 'opencv':
                for device_id in self.wrist_camera_id_numbers:
                    self.wrist_cameras.append(OpenCVCamera(device_id, self.wrist_image_shape, self.fps))
            elif self.wrist_camera_type == 'realsense':
                for serial_number in self.wrist_camera_id_numbers:
                    self.wrist_cameras.append(RealSenseCamera(self.wrist_image_shape, self.fps, serial_number))

        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.bind(f"tcp://*:{self.port}")

        if self.Unit_Test:
            self._init_performance_metrics()

        print("[Image Server] Image server has started, waiting for client connections...")

    def _init_performance_metrics(self):
        self.frame_count = 0
        self.time_window = 1.0
        self.frame_times = deque()
        self.start_time = time.time()

    def _update_performance_metrics(self, current_time):
        self.frame_times.append(current_time)
        while self.frame_times and self.frame_times[0] < current_time - self.time_window:
            self.frame_times.popleft()
        self.frame_count += 1

    def _print_performance_metrics(self, current_time):
        if self.frame_count % 30 == 0:
            elapsed = current_time - self.start_time
            fps = len(self.frame_times) / self.time_window
            print(f"[Image Server] Real-time FPS: {fps:.2f}, Total frames: {self.frame_count}, Time: {elapsed:.2f} s")

    def _close(self):
        for cam in self.head_cameras: cam.release()
        for cam in self.wrist_cameras: cam.release()
        self.socket.close()
        self.context.term()
        print("[Image Server] The server has been closed.")

    def stop(self):
        self.running = False

    def send_process(self):
        try:
            while self.running:
                head_frames = []
                for cam in self.head_cameras:
                    if self.head_camera_type == 'opencv':
                        color_image = cam.get_frame()
                        if color_image is None: break
                    elif self.head_camera_type == 'realsense':
                        res = cam.get_frame()
                        if res is None: break
                        color_image, depth_image = res # 完美解包
                        if color_image is None: break
                        
                    head_frames.append(color_image)
                    
                if len(head_frames) != len(self.head_cameras):
                    break
                
                # 🚨 护盾 2：绕过单张图片拼接 BUG
                if len(head_frames) == 1:
                    head_color = head_frames[0]
                else:
                    head_color = cv2.hconcat(head_frames)
                
                if self.wrist_cameras:
                    wrist_frames = []
                    for cam in self.wrist_cameras:
                        if self.wrist_camera_type == 'opencv':
                            color_image = cam.get_frame()
                            if color_image is None: break
                        elif self.wrist_camera_type == 'realsense':
                            res = cam.get_frame()
                            if res is None: break
                            color_image, depth_image = res
                            if color_image is None: break
                        wrist_frames.append(color_image)
                        
                    if len(wrist_frames) == 1:
                        wrist_color = wrist_frames[0]
                    elif len(wrist_frames) > 1:
                        wrist_color = cv2.hconcat(wrist_frames)

                    full_color = cv2.vconcat([head_color, wrist_color]) if head_color.shape[1] == wrist_color.shape[1] else head_color
                else:
                    full_color = head_color

                # 🚨 护盾 3：强制格式化为 OpenCV 的连续内存数组
                full_color_safe = np.ascontiguousarray(full_color, dtype=np.uint8)

                # 编码传输
                ret, buffer = cv2.imencode('.jpg', full_color_safe)
                if not ret:
                    print("[Image Server] Frame imencode is failed.")
                    continue

                jpg_bytes = buffer.tobytes()

                if self.Unit_Test:
                    timestamp = time.time()
                    frame_id = self.frame_count
                    header = struct.pack('dI', timestamp, frame_id) 
                    message = header + jpg_bytes
                else:
                    message = jpg_bytes

                self.socket.send(message)

                if self.Unit_Test:
                    current_time = time.time()
                    self._update_performance_metrics(current_time)
                    self._print_performance_metrics(current_time)

        except KeyboardInterrupt:
            print("[Image Server] Interrupted by user.")
        finally:
            self._close()

if __name__ == "__main__":
    config = {
        'fps':30,                                                          
        'head_camera_type': 'realsense',                                  
        'head_camera_image_shape': [480, 640],                            
        'head_camera_id_numbers': ["346122070621"],
    }
    
    server = ImageServer(config, Unit_Test=False)
    server.send_process()
