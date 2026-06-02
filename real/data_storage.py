import h5py
import time
import numpy as np
import logging

class ACTSaver:
    def __init__(self):
        self.filename = None
        self.file = None
        self.image_dataset_name = "head"
        self.state_dim = None

    def create(self, filename, init_size=500, max_size=10000, state_dim=16, image_shape=(480, 640, 3)):
        self.filename = filename
        self.state_dim = int(state_dim)
        height, width, channels = image_shape
        # 增加 rdcc_nbytes 提升缓存写入性能 (2MB)
        self.file = h5py.File(filename, 'w', rdcc_nbytes=1024 ** 2 * 2)

        # 记录是否为仿真数据 (ACT 要求)
        self.file.attrs['sim'] = False

        # 创建 observation 组
        obs = self.file.create_group('observations')

        # ACT 标准数据集字段
        obs.create_dataset('qpos', (init_size, self.state_dim), maxshape=(None, self.state_dim), dtype='float32')
        obs.create_dataset('qvel', (init_size, self.state_dim), maxshape=(None, self.state_dim), dtype='float32')
        self.file.create_dataset('action', (init_size, self.state_dim), maxshape=(None, self.state_dim), dtype='float32')

        # 图像组 (预分配一块可以 Resize 的空间)
        images = obs.create_group('images')
        images.create_dataset(self.image_dataset_name, 
                              (init_size, height, width, channels), 
                              maxshape=(None, height, width, channels), 
                              dtype='uint8',
                              chunks=(1, height, width, channels), # 每次分块处理1帧图像
                              compression='gzip', 
                              compression_opts=9)

        logging.info(f"成功创建数据集: {filename}")

    def save_episode_once(self, qpos_list, qvel_list, action_list, image_list):
        """一次性保存一整段示教，避免在控制循环中产生 IO 阻塞"""
        if self.file is None:
            return

        qpos_arr = np.asarray(qpos_list, dtype=np.float32)
        qvel_arr = np.asarray(qvel_list, dtype=np.float32)
        action_arr = np.asarray(action_list, dtype=np.float32)
        image_arr = np.asarray(image_list, dtype=np.uint8)
        num_steps = len(action_list)

        if num_steps == 0:
            logging.warning("没有可保存的数据帧，跳过保存。")
            return

        if qpos_arr.ndim != 2 or qvel_arr.ndim != 2 or action_arr.ndim != 2:
            raise ValueError("qpos/qvel/action 数据维度不正确，期望为二维数组。")

        state_dim = qpos_arr.shape[1]
        if qvel_arr.shape[1] != state_dim or action_arr.shape[1] != state_dim:
            raise ValueError(
                f"状态维度不一致: qpos={qpos_arr.shape}, qvel={qvel_arr.shape}, action={action_arr.shape}"
            )

        if self.state_dim != state_dim:
            raise ValueError(f"保存器维度与数据不一致: saver={self.state_dim}, data={state_dim}")

        # 调整数据集大小以匹配实际采集的步数
        self.file['observations/qpos'].resize((num_steps, state_dim))
        self.file['observations/qvel'].resize((num_steps, state_dim))
        self.file['action'].resize((num_steps, state_dim))
        self.file[f'observations/images/{self.image_dataset_name}'].resize(image_arr.shape)

        # 批量写入数据
        self.file['observations/qpos'][:] = qpos_arr
        self.file['observations/qvel'][:] = qvel_arr
        self.file['action'][:] = action_arr
        self.file[f'observations/images/{self.image_dataset_name}'][:] = image_arr

        logging.info(f"保存完毕! 共 {num_steps} 帧数据。")

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None
