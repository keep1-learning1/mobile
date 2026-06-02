# import pyrealsense2 as rs
# import numpy as np
# import cv2

# def main():
#     # 1. 配置深度和彩色数据流
#     pipeline = rs.pipeline()
#     config = rs.config()

#     # 检查是否有连接的设备
#     try:
#         pipeline_wrapper = rs.pipeline_wrapper(pipeline)
#         pipeline_profile = config.resolve(pipeline_wrapper)
#         device = pipeline_profile.get_device()
#         print(f"成功连接到 RealSense 设备: {device.get_info(rs.camera_info.name)}")
#     except RuntimeError as e:
#         print("未检测到 RealSense 相机，请检查 USB 连接。")
#         return

#     # 启用深度流，分辨率 640x480，帧率 30
#     config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
#     # 启用彩色流，分辨率 640x480，格式 BGR8（适配 OpenCV），帧率 30
#     config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

#     # 2. 启动数据流
#     pipeline.start(config)
#     print("相机已启动，按 'q' 或 'ESC' 键退出...")

#     try:
#         while True:
#             # 3. 等待获取一对连贯的帧：深度和彩色
#             frames = pipeline.wait_for_frames()
#             depth_frame = frames.get_depth_frame()
#             color_frame = frames.get_color_frame()

#             # 如果没有获取到数据，则跳过当前循环
#             if not depth_frame or not color_frame:
#                 continue

#             # 4. 将图像数据转换为 numpy 数组
#             depth_image = np.asanyarray(depth_frame.get_data())
#             color_image = np.asanyarray(color_frame.get_data())

#             # 5. 对深度图像应用伪彩色映射（便于人眼观察远近）
#             # alpha 参数用于缩放深度值，你可能需要根据实际场景的远近调整 alpha 的值 (例如 0.03 - 0.08)
#             depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)

#             # 获取图像尺寸
#             depth_colormap_dim = depth_colormap.shape
#             color_colormap_dim = color_image.shape

#             # 6. 将彩色图和深度图水平拼接在一起
#             # 确保两张图片尺寸相同以便拼接 (通常配置相同时尺寸是一致的)
#             if depth_colormap_dim != color_colormap_dim:
#                 resized_color_image = cv2.resize(color_image, dsize=(depth_colormap_dim[1], depth_colormap_dim[0]), interpolation=cv2.INTER_AREA)
#                 images = np.hstack((resized_color_image, depth_colormap))
#             else:
#                 images = np.hstack((color_image, depth_colormap))

#             # 7. 显示图像
#             cv2.namedWindow('RealSense Camera Stream', cv2.WINDOW_AUTOSIZE)
#             cv2.imshow('RealSense Camera Stream', images)

#             # 监听键盘事件，按 'q' 键或 'ESC' 键退出循环
#             key = cv2.waitKey(1)
#             if key & 0xFF == ord('q') or key == 27:
#                 break

#     finally:
#         # 8. 释放资源并停止数据流
#         pipeline.stop()
#         cv2.destroyAllWindows()
#         print("相机流已关闭。")

# if __name__ == "__main__":
#     main()


import h5py, numpy as np
path = "collected_data/episode_20260325-190717.hdf5"
with h5py.File(path, "r") as f:
    qpos = f["observations/qpos"][:]
    action = f["action"][:]
    print("qpos first:", qpos[0])
    print("qpos last:", qpos[-1])
    print("action first:", action[0])
    print("action last:", action[-1])
    print("gripper action min/max:", action[:, -1].min(), action[:, -1].max())
