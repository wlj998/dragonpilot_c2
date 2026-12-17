import numpy as np
from common.realtime import sec_since_boot, DT_MDL
from common.numpy_fast import interp
from system.swaglog import cloudlog
from selfdrive.dragonpilot.controls_0816.lib.lateral_mpc_lib.lat_mpc import LateralMpc
from selfdrive.controls.lib.drive_helpers import CONTROL_N, MPC_COST_LAT, LAT_MPC_N, get_lane_laneless_mode
from selfdrive.controls.lib.lane_planner import LanePlanner, TRAJECTORY_SIZE
from selfdrive.controls.lib.desire_helper import DesireHelper, LaneChangeState
import cereal.messaging as messaging
from cereal import log
from system.hardware import TICI
from common.params import Params

# [wb] 车主需求：变道更柔和 —— 缓缓切换道路、缓缓拉正。
#   诊断：变道时 desire_helper 在 0.5s 内把车道线概率乘到 0，规划器切到纯模型路径，
#         MPC 以原厂 STEER_RATE=1.0 猛追新路径 → 方向盘打得猛；淡入阶段约束力回来得晚，
#         车继续往外飘 → 回正迟、贴对侧边线。
#   改法：只在变道期间（desire 为 laneChangeLeft/Right）提高 MPC 的 steer_rate_cost，
#         求解器惩罚「快速打方向」。2026-11-16 起按阶段拆分：起步 2.0 缓切、回正 1.0 原厂速度。
#   正常车道保持仍是原厂 1.0，零影响。倍数 2.0 取自 dragonpilot 0813 版
#   dp_lateral_steer_rate_cost 的官方上限（min 0.5 / max 2.0）。
#   _WB_SOFT_LC=False 完全恢复原厂；倍数越大越缓（1.5 接近原厂，2.5~3.0 更肉）。
_WB_SOFT_LC = True
_WB_LC_STEER_RATE_MULT = 2.5   # 起步/横移阶段：越大越缓 (v5: 2.0->2.5, 用户仍觉起步打方向明显)
_WB_LC_RETURN_MULT = 1.6       # 回正阻尼 v6: 1.0=欠阻尼过冲贴边 / 1.5=仍略冲(v3实测) / 1.6=平衡(11-27实测稳定偏移+1.3°) / 1.7=过大(11-28实测稳定偏移+4.0°,回正拖沓停偏处) / 2.0=太迟。2026-11-28 用户反馈拉回过大 -> 1.7退回1.6
#   [wb] 2026-11-18 v4: v3 的 1.5 实车仍略冲过头、往对侧边线贴 -> 提到 1.7 加阻尼


class LateralPlanner:
  def __init__(self, CP):
    self.LP = LanePlanner(False if not TICI else Params().get_bool('WideCameraOnly'))
    self.DH = DesireHelper()

    # Vehicle model parameters used to calculate lateral movement of car
    self.factor1 = CP.wheelbase - CP.centerToFront
    self.factor2 = (CP.centerToFront * CP.mass) / (CP.wheelbase * CP.tireStiffnessRear)
    self.last_cloudlog_t = 0
    self.solution_invalid_cnt = 0

    self.path_xyz = np.zeros((TRAJECTORY_SIZE, 3))
    self.plan_yaw = np.zeros((TRAJECTORY_SIZE,))
    self.plan_curv_rate = np.zeros((TRAJECTORY_SIZE,))
    self.t_idxs = np.arange(TRAJECTORY_SIZE)
    self.y_pts = np.zeros(TRAJECTORY_SIZE)
    self.d_path_xyz = np.zeros((TRAJECTORY_SIZE, 3))

    self.lat_mpc = LateralMpc()
    self.reset_mpc(np.zeros(4))

    # dp
    self.dp_lanelines_enable = False
    self.dp_lanelines_active = False
    self.dp_camera_offset = 4 if TICI else -6
    self.dp_path_offset = 4 if TICI else 0

  def reset_mpc(self, x0=np.zeros(4)):
    self.x0 = x0
    self.lat_mpc.reset(x0=self.x0)

  def update(self, sm):
    v_ego = sm['carState'].vEgo
    measured_curvature = sm['controlsState'].curvature
    if sm.updated['dragonConf']:
      self.dp_lanelines_enable = sm['dragonConf'].dpLateralLanelines
      self.dp_camera_offset = sm['dragonConf'].dpLateralCameraOffset
      self.dp_path_offset = sm['dragonConf'].dpLateralPathOffset
      if sm['controlsState'].dpLateralAltActive and sm['dragonConf'].dpLateralAltLanelines:
        self.dp_lanelines_enable = True
        self.dp_camera_offset = sm['dragonConf'].dpLateralAltCameraOffset
        self.dp_path_offset = sm['dragonConf'].dpLateralAltPathOffset

    # Parse model predictions
    md = sm['modelV2']
    # update camera/path offset to lane planner
    self.LP.update_dp_camera_offsets(self.dp_camera_offset, self.dp_path_offset)
    # Parse model predictions
    self.LP.parse_model(md)
    if len(md.position.x) == TRAJECTORY_SIZE and len(md.orientation.x) == TRAJECTORY_SIZE:
      self.path_xyz = np.column_stack([md.position.x, md.position.y, md.position.z])
      self.t_idxs = np.array(md.position.t)
      self.plan_yaw = np.array(md.orientation.z)

    # Lane change logic
    lane_change_prob = self.LP.l_lane_change_prob + self.LP.r_lane_change_prob
    self.DH.update(sm['carState'], sm['carControl'].latActive, lane_change_prob, sm['dragonConf'], md)

    # [wb] 柔和变道：起步压住（缓切），回正放开（及时拉正）
    #   2026-11-16 修正：v1 两阶段都用 2.0 导致回正也被拖慢；现按 lane_change_state 拆开。
    if _WB_SOFT_LC and self.DH.desire in (log.LateralPlan.Desire.laneChangeRight, log.LateralPlan.Desire.laneChangeLeft):
      if self.DH.lane_change_state == LaneChangeState.laneChangeFinishing:
        steer_rate_cost = MPC_COST_LAT.STEER_RATE * _WB_LC_RETURN_MULT
      else:
        steer_rate_cost = MPC_COST_LAT.STEER_RATE * _WB_LC_STEER_RATE_MULT
    else:
      steer_rate_cost = MPC_COST_LAT.STEER_RATE

    # Turn off lanes during lane change
    if self.DH.desire == log.LateralPlan.Desire.laneChangeRight or self.DH.desire == log.LateralPlan.Desire.laneChangeLeft:
      self.LP.lll_prob *= self.DH.lane_change_ll_prob
      self.LP.rll_prob *= self.DH.lane_change_ll_prob

    # dynamic laneline/laneless logic
    # decide if we want to use lanelines or laneless
    if self.dp_lanelines_enable:
      self.dp_lanelines_active = get_lane_laneless_mode(self.LP.lll_prob, self.LP.rll_prob, self.dp_lanelines_active)
    else:
      self.dp_lanelines_active = False

    # Calculate final driving path and set MPC costs
    if self.dp_lanelines_active:
      self.d_path_xyz = self.LP.get_d_path(v_ego, self.t_idxs, self.path_xyz)
      self.lat_mpc.set_weights(MPC_COST_LAT.PATH, MPC_COST_LAT.HEADING, steer_rate_cost)
    else:
      self.d_path_xyz = self.path_xyz
      # Heading cost is useful at low speed, otherwise end of plan can be off-heading
      heading_cost = interp(v_ego, [5.0, 10.0], [MPC_COST_LAT.HEADING, 0.15])
      self.lat_mpc.set_weights(MPC_COST_LAT.PATH, heading_cost, steer_rate_cost)

    y_pts = np.interp(v_ego * self.t_idxs[:LAT_MPC_N + 1], np.linalg.norm(self.d_path_xyz, axis=1), self.d_path_xyz[:, 1])
    heading_pts = np.interp(v_ego * self.t_idxs[:LAT_MPC_N + 1], np.linalg.norm(self.path_xyz, axis=1), self.plan_yaw)
    curv_rate_pts = np.interp(v_ego * self.t_idxs[:LAT_MPC_N + 1], np.linalg.norm(self.path_xyz, axis=1), self.plan_curv_rate)
    self.y_pts = y_pts

    assert len(y_pts) == LAT_MPC_N + 1
    assert len(heading_pts) == LAT_MPC_N + 1
    assert len(curv_rate_pts) == LAT_MPC_N + 1
    lateral_factor = max(0, self.factor1 - (self.factor2 * v_ego**2))
    p = np.array([v_ego, lateral_factor])
    self.lat_mpc.run(self.x0,
                     p,
                     y_pts,
                     heading_pts,
                     curv_rate_pts)
    # init state for next
    # mpc.u_sol is the desired curvature rate given x0 curv state.
    # with x0[3] = measured_curvature, this would be the actual desired rate.
    # instead, interpolate x_sol so that x0[3] is the desired curvature for lat_control.
    self.x0[3] = interp(DT_MDL, self.t_idxs[:LAT_MPC_N + 1], self.lat_mpc.x_sol[:, 3])

    #  Check for infeasible MPC solution
    mpc_nans = np.isnan(self.lat_mpc.x_sol[:, 3]).any()
    t = sec_since_boot()
    if mpc_nans or self.lat_mpc.solution_status != 0:
      self.reset_mpc()
      self.x0[3] = measured_curvature
      if t > self.last_cloudlog_t + 5.0:
        self.last_cloudlog_t = t
        cloudlog.warning("Lateral mpc - nan: True")

    if self.lat_mpc.cost > 20000. or mpc_nans:
      self.solution_invalid_cnt += 1
    else:
      self.solution_invalid_cnt = 0

  def publish(self, sm, pm):
    plan_solution_valid = self.solution_invalid_cnt < 2
    plan_send = messaging.new_message('lateralPlan')
    plan_send.valid = sm.all_checks(service_list=['carState', 'controlsState', 'modelV2'])

    lateralPlan = plan_send.lateralPlan
    lateralPlan.modelMonoTime = sm.logMonoTime['modelV2']
    lateralPlan.dPathPoints = self.y_pts.tolist()
    lateralPlan.psis = self.lat_mpc.x_sol[0:CONTROL_N, 2].tolist()
    lateralPlan.curvatures = self.lat_mpc.x_sol[0:CONTROL_N, 3].tolist()
    lateralPlan.curvatureRates = [float(x) for x in self.lat_mpc.u_sol[0:CONTROL_N - 1]] + [0.0]

    lateralPlan.mpcSolutionValid = bool(plan_solution_valid)
    lateralPlan.solverExecutionTime = self.lat_mpc.solve_time

    lateralPlan.desire = self.DH.desire
    lateralPlan.useLaneLines = self.dp_lanelines_active
    lateralPlan.laneChangeState = self.DH.lane_change_state
    lateralPlan.laneChangeDirection = self.DH.lane_change_direction

    plan_send.lateralPlan.dPathWLinesX = [float(x) for x in self.d_path_xyz[:, 0]]
    plan_send.lateralPlan.dPathWLinesY = [float(y) for y in self.d_path_xyz[:, 1]]

    pm.send('lateralPlan', plan_send)
