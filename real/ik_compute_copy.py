import casadi                                                                       
import meshcat.geometry as mg
import numpy as np
import pinocchio as pin                             
import time
from pinocchio import casadi as cpin    
from pinocchio.visualize import MeshcatVisualizer   
import os
import sys
import logging
logger_mp = logging.getLogger(__name__)
parent2_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(parent2_dir)

# 优先导入仓库内的平滑滤波器，避免因工作目录不同导致滤波器失效。
try:
    from real.weighted_moving_filter import WeightedMovingFilter
except ImportError:
    WeightedMovingFilter = None

class REALMAN_IK:
    def __init__(self, Unit_Test=False, Visualization=False):
        np.set_printoptions(precision=5, suppress=True, linewidth=200)

        self.Unit_Test = Unit_Test
        self.Visualization = Visualization

        base = './assets/realman'
        urdf_path = os.path.join(base, 'upper_robot_description_copy.urdf')
        mesh_paths = [base]
        self.robot = pin.RobotWrapper.BuildFromURDF(urdf_path, mesh_paths)

        # ================= 单臂 7-DOF 配置 =================
        print("[system] joint names:", self.robot.model.names)
        allowed_arm_joints = {
            f"joint_{i}" for i in range(1, 8)
        }
        allowed_arm_joints.update({"l_hand_joint"})

        self.mixed_jointsToLockIDs = [
            joint_name
            for joint_name in self.robot.model.names
            if joint_name != "universe" and joint_name not in allowed_arm_joints
        ]

        self.reduced_robot = self.robot.buildReducedRobot(
            list_of_joints_to_lock=self.mixed_jointsToLockIDs,
            reference_configuration=np.array([0.0] * self.robot.model.nq),
        )

        if self.reduced_robot.model.nq == 0:
            print(f"【🔴致命错误】被锁死的关节: {self.mixed_jointsToLockIDs}")
            raise ValueError("所有关节都被锁死了！请对比终端打印的【所有的关节名称】，把 allowed_arm_joints 里的 'joint1' 改成你真实的关节名字！")

        end_effector_name = "link_7" 
        if self.reduced_robot.model.existFrame(end_effector_name):
            self.L_hand_id = self.reduced_robot.model.getFrameId(end_effector_name)
        else:
            print(f"\n【系统】当前 URDF 中所有的 Frame 名称: {[f.name for f in self.robot.model.frames]}")
            raise ValueError(f"找不到名为 '{end_effector_name}' 的末端执行器！")

        self.camera_frame_id = None
        if self.reduced_robot.model.existFrame("camera_link"):
            self.camera_frame_id = self.reduced_robot.model.getFrameId("camera_link")
            neutral_q = pin.neutral(self.reduced_robot.model)
            pin.forwardKinematics(self.reduced_robot.model, self.reduced_robot.data, neutral_q)
            pin.updateFramePlacements(self.reduced_robot.model, self.reduced_robot.data)
            self.camera_pose_world = self.reduced_robot.data.oMf[self.camera_frame_id].copy()
        else:
            self.camera_pose_world = pin.SE3.Identity()

        # ================= Casadi 符号计算 =================
        self.cmodel = cpin.Model(self.reduced_robot.model)
        self.cdata = self.cmodel.createData()

        self.cq = casadi.SX.sym("q", self.reduced_robot.model.nq, 1) 
        self.cTf = casadi.SX.sym("tf_l", 4, 4)

        cpin.forwardKinematics(self.cmodel, self.cdata, self.cq)

        frame_obj = self.reduced_robot.model.frames[self.L_hand_id]
        parent_joint_id = frame_obj.parentJoint
        frame_placement = frame_obj.placement

        c_oMi = self.cdata.oMi[parent_joint_id]

        c_oMf_translation = c_oMi.translation + c_oMi.rotation @ frame_placement.translation
        c_oMf_rotation = c_oMi.rotation @ frame_placement.rotation

        self.translational_error = casadi.Function(
            "translational_error",
            [self.cq, self.cTf],
            [c_oMf_translation - self.cTf[:3,3]]
        )
        self.rotational_error = casadi.Function(
            "rotational_error",
            [self.cq, self.cTf],
            [cpin.log3(c_oMf_rotation @ self.cTf[:3,:3].T)]
        )

        # ================= 定义优化问题 =================
        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(self.reduced_robot.model.nq)
        self.var_q_last = self.opti.parameter(self.reduced_robot.model.nq)   # for smooth
        self.param_tf = self.opti.parameter(4, 4)

        self.translational_cost = casadi.sumsqr(self.translational_error(self.var_q, self.param_tf))
        self.rotation_cost = casadi.sumsqr(self.rotational_error(self.var_q, self.param_tf))
        self.regularization_cost = casadi.sumsqr(self.var_q)
        self.smooth_cost = casadi.sumsqr(self.var_q - self.var_q_last)

        elbow_joint_id = self.reduced_robot.model.getJointId("joint_3")
        elbow_q_index = self.reduced_robot.model.joints[elbow_joint_id].idx_q
        self.elbow_cost = casadi.sumsqr(self.var_q[elbow_q_index])

        self.opti.subject_to(self.opti.bounded(
            self.reduced_robot.model.lowerPositionLimit,
            self.var_q,
            self.reduced_robot.model.upperPositionLimit)
        )

        # 【核心修复区】：重新分配权重，彻底解决关节乱跳！
        # 1000：保证位置极其精准
        # 100 ：保证姿态精准
        # 10.0：【关键】大幅提高平滑度权重，强力抑制关节突变！原先的 0.1 太小了。
        # 0.1 ：保持肘部下垂趋势
        # 0.01：微弱的正则化，防止在零空间乱飘
        cost = 1000.0 * self.translational_cost + \
               100.0 * self.rotation_cost + \
               10.0 * self.smooth_cost + \
               0.1 * self.elbow_cost + \
               0.01 * self.regularization_cost

        self.opti.minimize(cost)

        opts = {
            'ipopt': {
                'print_level': 0,
                'max_iter': 50,
                'tol': 1e-5   # 稍微放宽容差，加快计算且防止过拟合跳变
            },
            'print_time': False,
            'calc_lam_p': False 
        }
        self.opti.solver("ipopt", opts)

        self.init_data = np.zeros(self.reduced_robot.model.nq)

        # 你的平滑滤波器
        if WeightedMovingFilter is not None:
            self.smooth_filter = WeightedMovingFilter(
                np.array([0.4, 0.3, 0.2, 0.1]),
                self.reduced_robot.model.nq,
            )
        else:
            self.smooth_filter = None

        self.vis = None

        # ================= 可视化配置 =================
        if self.Visualization:
            self.vis = MeshcatVisualizer(self.reduced_robot.model, self.reduced_robot.collision_model, self.reduced_robot.visual_model)
            self.vis.initViewer(open=True) 
            self.vis.loadViewerModel("pinocchio") 
            frame_ids = [self.reduced_robot.model.getFrameId('l_hand_base_link')]
            self.vis.displayFrames(True, frame_ids=frame_ids, axis_length=0.15, axis_width=5)
            self.vis.display(pin.neutral(self.reduced_robot.model))

            frame_viz_names = ['L_ee_target']
            FRAME_AXIS_POSITIONS = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]]).astype(np.float32).T
            FRAME_AXIS_COLORS = np.array([[1, 0, 0], [1, 0.6, 0], [0, 1, 0], [0.6, 1, 0], [0, 0, 1], [0, 0.6, 1]]).astype(np.float32).T
            for frame_viz_name in frame_viz_names:
                self.vis.viewer[frame_viz_name].set_object(
                    mg.LineSegments(
                        mg.PointsGeometry(position=0.1 * FRAME_AXIS_POSITIONS, color=FRAME_AXIS_COLORS),
                        mg.LineBasicMaterial(linewidth=20, vertexColors=True)
                    )
                )

    def scale_arm(self, human_pose, human_arm_length=0.55, robot_arm_length=0.8):
        scale_factor = robot_arm_length / human_arm_length
        robot_pose = human_pose.copy()
        robot_pose[:3, 3] *= scale_factor
        return robot_pose

    # ================= 核心求解函数 =================
    def solve_ik(self, wrist_pose, current_motor_q=None, current_motor_dq=None):
        wrist_pose = np.asarray(wrist_pose, dtype=float)
        if wrist_pose.shape != (4, 4):
            raise ValueError("wrist_pose must be 4x4 homogeneous matrices")

        # 【修复1】：如果传入的已经是相对于基座(base)的绝对位姿，屏蔽相机的相对坐标转换。
        # 如果您的位姿是从相机检测来的，才需要打开这里。当前为了测试绝对位置，我们直接使用 copy。
        wrist_world = wrist_pose.copy()

        # 确保 current_motor_q 的数据类型和维度完全干净，防止脏数据干扰 warm start
        if current_motor_q is not None:
            self.init_data = np.array(current_motor_q).flatten()

        # 设置求解器的初始猜测 (Warm Start)
        self.opti.set_initial(self.var_q, self.init_data)
        # 将当前真实角度传给平滑惩罚项 (抑制跳变)
        self.opti.set_value(self.var_q_last, self.init_data)

        # 【修复2】：致命错误！彻底屏蔽 scale_arm！
        # 这个操作会将目标的 x, y, z 坐标强行放大 1.45 倍，是导致法兰盘误差极大的元凶。
        # wrist_world = self.scale_arm(wrist_world) 

        if self.Visualization:
            self.vis.viewer['L_ee_target'].set_transform(wrist_world)

        self.opti.set_value(self.param_tf, wrist_world)

        try:
            sol = self.opti.solve()
            sol_q = self.opti.value(self.var_q)

            if self.smooth_filter is not None:
                self.smooth_filter.add_data(sol_q)
                sol_q = self.smooth_filter.filtered_data

            if current_motor_dq is not None:
                v = current_motor_dq * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            self.init_data = sol_q
            sol_tauff = pin.rnea(self.reduced_robot.model, self.reduced_robot.data, sol_q, v, np.zeros(self.reduced_robot.model.nv))

            if self.Visualization:
                self.vis.display(sol_q)

            return sol_q, sol_tauff

        except Exception as e:
            # 即使未完全收敛，也返回当前求解到的最优点
            logger_mp.error(f"[IK Warning] IPOPT未完全收敛，取当前最优近似解。")
            sol_q = self.opti.debug.value(self.var_q)

            if self.smooth_filter is not None:
                self.smooth_filter.add_data(sol_q)
                sol_q = self.smooth_filter.filtered_data

            if current_motor_dq is not None:
                v = current_motor_dq * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            self.init_data = sol_q
            sol_tauff = pin.rnea(self.reduced_robot.model, self.reduced_robot.data, sol_q, v, np.zeros(self.reduced_robot.model.nv))

            if self.Visualization:
                self.vis.display(sol_q)

            return sol_q, sol_tauff
