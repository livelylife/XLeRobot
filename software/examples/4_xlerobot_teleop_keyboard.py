import time
import sys
import threading
import termios
import tty
import select
import argparse
import json
from datetime import datetime
from pathlib import Path

sys.path.insert(0, "/home/wisx/workspace/lerobot/src")

from lerobot.robots.xlerobot.xlerobot import XLerobot
from lerobot.robots.xlerobot.config_xlerobot import XLerobotConfig
from lerobot.robots.xlerobot.imu import JY61PSensor, detect_jy61p
from lerobot.model.SO101Robot import SO101Kinematics


# Base teleop speed gears.  Gear 1 is the previous default; 0 is slower; 4-5 are faster.
SPEED_GEARS = [
    (0.03, 10.0),  # gear 0
    (0.05, 20.0),  # gear 1 (default)
    (0.08, 30.0),  # gear 2
    (0.12, 40.0),  # gear 3
    (0.16, 50.0),  # gear 4
    (0.20, 60.0),  # gear 5
]
SPEED_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "teleop_speed.json"
DEFAULT_SPEED_GEAR = 1


def speed_gear_line(index):
    linear, angular = SPEED_GEARS[index]
    return f"速度档位{index}：线速度 {linear:.2f} m/s，角速度 {angular:.0f} °/s"


def load_speed_gear(path=SPEED_CONFIG_PATH):
    """Return the persisted gear index, falling back to gear 1."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        gear = int(data.get("gear", DEFAULT_SPEED_GEAR))
    except FileNotFoundError:
        return DEFAULT_SPEED_GEAR
    except (OSError, ValueError, TypeError) as exc:
        print(f"⚠️ 读取速度档位配置失败，使用{DEFAULT_SPEED_GEAR}档: {exc}")
        return DEFAULT_SPEED_GEAR
    if not 0 <= gear < len(SPEED_GEARS):
        print(f"⚠️ 速度档位配置 {gear} 超出范围，使用{DEFAULT_SPEED_GEAR}档")
        return DEFAULT_SPEED_GEAR
    return gear


def save_speed_gear(path, index):
    """Persist the selected gear so the next startup uses it."""
    linear, angular = SPEED_GEARS[index]
    payload = {"gear": index, "linear_speed_mps": linear, "angular_speed_degps": angular}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


# === SSH 键盘监听类 (支持长按) ===
class SSHKeyboard:
    def __init__(self):
        self.keys = {}
        self.running = False
        self.thread = None
        self.settings = termios.tcgetattr(sys.stdin)

    def connect(self):
        self.running = True
        self.thread = threading.Thread(target=self._listen, daemon=True)
        self.thread.start()

    def disconnect(self):
        self.running = False
        if self.thread: self.thread.join(timeout=1.0)
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)

    def get_pressed_keys(self):
        return set(self.keys.keys())

    def _listen(self):
        try:
            tty.setcbreak(sys.stdin.fileno())
            while self.running:
                # Read keys with a short timeout to detect key releases
                if select.select([sys.stdin], [], [], 0.05)[0]:
                    key = sys.stdin.read(1)
                    if key: self.keys[key] = True
                else:  # No key pressed in the last 50ms, clear all keys
                    self.keys.clear()
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)


# === Keymaps, Arm and Head Control Classes ===
LEFT_KEYMAP = {'shoulder_pan+': 'e', 'shoulder_pan-': 'q', 'wrist_roll+': 'r', 'wrist_roll-': 'f', 'gripper+': 't',
               'gripper-': 'g', 'x+': 'w', 'x-': 's', 'y+': 'a', 'y-': 'd', 'pitch+': 'z', 'pitch-': 'x', 'reset': 'c',
               "head_motor_1+": "<", "head_motor_1-": ">", "head_motor_2+": ",", "head_motor_2-": ".", 'triangle': 'y'}
RIGHT_KEYMAP = {'shoulder_pan+': '9', 'shoulder_pan-': '7', 'wrist_roll+': '/', 'wrist_roll-': '*', 'gripper+': '+',
                'gripper-': '-', 'x+': '8', 'x-': '2', 'y+': '4', 'y-': '6', 'pitch+': '1', 'pitch-': '3', 'reset': '0',
                'triangle': 'Y'}
LEFT_JOINT_MAP = {"shoulder_pan": "left_arm_shoulder_pan", "shoulder_lift": "left_arm_shoulder_lift",
                  "elbow_flex": "left_arm_elbow_flex", "wrist_flex": "left_arm_wrist_flex",
                  "wrist_roll": "left_arm_wrist_roll", "gripper": "left_arm_gripper"}
RIGHT_JOINT_MAP = {"shoulder_pan": "right_arm_shoulder_pan", "shoulder_lift": "right_arm_shoulder_lift",
                   "elbow_flex": "right_arm_elbow_flex", "wrist_flex": "right_arm_wrist_flex",
                   "wrist_roll": "right_arm_wrist_roll", "gripper": "right_arm_gripper"}
HEAD_MOTOR_MAP = {"head_motor_1": "head_motor_1", "head_motor_2": "head_motor_2"}


class SimpleHeadControl:
    def __init__(self, initial_obs, kp=0.81):
        self.kp = kp;
        self.degree_step = 1
        self.target_positions = {"head_motor_1": initial_obs.get("head_motor_1.pos", 0.0),
                                 "head_motor_2": initial_obs.get("head_motor_2.pos", 0.0)}
        self.zero_pos = {"head_motor_1": 0.0, "head_motor_2": 0.0}

    def move_to_zero_position(self, robot):
        self.target_positions = self.zero_pos.copy(); robot.send_action(self.p_control_action(robot))

    def handle_keys(self, key_state):
        if key_state.get('head_motor_1+'): self.target_positions["head_motor_1"] += self.degree_step
        if key_state.get('head_motor_1-'): self.target_positions["head_motor_1"] -= self.degree_step
        if key_state.get('head_motor_2+'): self.target_positions["head_motor_2"] += self.degree_step
        if key_state.get('head_motor_2-'): self.target_positions["head_motor_2"] -= self.degree_step

    def p_control_action(self, robot):
        obs = robot.get_observation();
        action = {}
        for motor in self.target_positions:
            current = obs.get(f"{HEAD_MOTOR_MAP[motor]}.pos", 0.0);
            error = self.target_positions[motor] - current
            action[f"{HEAD_MOTOR_MAP[motor]}.pos"] = current + self.kp * error
        return action


class SimpleTeleopArm:
    def __init__(self, kinematics, joint_map, initial_obs, prefix="left", kp=0.81):
        self.kinematics, self.joint_map, self.prefix, self.kp = kinematics, joint_map, prefix, kp
        self.joint_positions = {j.replace(f"{prefix}_arm_", ""): initial_obs[f"{j}.pos"] for j in joint_map.values()}
        self.current_x, self.current_y, self.pitch = 0.1629, 0.1131, 0.0
        self.degree_step, self.xy_step = 1, 0.0021
        # Hold the observed pose on startup. Zero is an explicit reset command.
        self.target_positions = self.joint_positions.copy()
        self.zero_pos = {k: 0.0 for k in self.joint_positions}
        self.pitch = sum(self.target_positions[j] for j in ('shoulder_lift', 'elbow_flex', 'wrist_flex'))

    def move_to_zero_position(self, robot):
        self.target_positions = self.zero_pos.copy();
        self.current_x, self.current_y, self.pitch = 0.1629, 0.1131, 0.0
        self.target_positions["wrist_flex"] = 0.0;
        robot.send_action(self.p_control_action(robot))

    def handle_keys(self, key_state):
        if key_state.get('shoulder_pan+'): self.target_positions["shoulder_pan"] += self.degree_step
        if key_state.get('shoulder_pan-'): self.target_positions["shoulder_pan"] -= self.degree_step
        if key_state.get('wrist_roll+'): self.target_positions["wrist_roll"] += self.degree_step
        if key_state.get('wrist_roll-'): self.target_positions["wrist_roll"] -= self.degree_step
        if key_state.get('gripper+'): self.target_positions["gripper"] += self.degree_step
        if key_state.get('gripper-'): self.target_positions["gripper"] -= self.degree_step
        if key_state.get('pitch+'): self.pitch += self.degree_step
        if key_state.get('pitch-'): self.pitch -= self.degree_step
        moved = False
        if key_state.get('x+'): self.current_x += self.xy_step; moved = True
        if key_state.get('x-'): self.current_x -= self.xy_step; moved = True
        if key_state.get('y+'): self.current_y += self.xy_step; moved = True
        if key_state.get('y-'): self.current_y -= self.xy_step; moved = True
        if moved:
            try:
                j2, j3 = self.kinematics.inverse_kinematics(self.current_x, self.current_y)
                self.target_positions["shoulder_lift"], self.target_positions["elbow_flex"] = j2, j3
            except:
                pass
        self.target_positions["wrist_flex"] = -self.target_positions["shoulder_lift"] - self.target_positions[
            "elbow_flex"] + self.pitch

    def p_control_action(self, robot):
        obs, action = robot.get_observation(), {}
        for j_name, j_map in self.joint_map.items():
            error = self.target_positions[j_name] - obs[f"{j_map}.pos"]
            action[f"{j_map}.pos"] = obs[f"{j_map}.pos"] + self.kp * error
        return action


def print_robot_status(robot):
    print("\n" + "=" * 50 + "\n      🤖 机器人硬件状态报告 🤖\n" + "=" * 50)
    config = robot.config
    print(f"\n--- Port {config.port1} (Bus 1) ---")
    if config.enable_left_arm:
        print(
            f"  - 左臂:  配置启用 -> {'✅ 已连接' if robot.left_arm_motors and robot.bus1 and robot.bus1.is_connected else '❌ 未检测到'}")
    else:
        print("  - 左臂:  配置禁用")
    if config.enable_head:
        print(
            f"  - 头部:  配置启用 -> {'✅ 已连接' if robot.head_motors and robot.bus1 and robot.bus1.is_connected else '❌ 未检测到'}")
    else:
        print("  - 头部:  配置禁用")
    print(f"\n--- Port {config.port2} (Bus 2) ---")
    if config.enable_right_arm:
        print(
            f"  - 右臂: 配置启用 -> {'✅ 已连接' if robot.right_arm_motors and robot.bus2 and robot.bus2.is_connected else '❌ 未检测到'}")
    else:
        print("  - 右臂: 配置禁用")
    if config.enable_base:
        print(
            f"  - 底盘:  配置启用 -> {'✅ 已连接' if robot.base_motors and robot.bus2 and robot.bus2.is_connected else '❌ 未检测到'}")
    else:
        print("  - 底盘:  配置禁用")
    print("=" * 50 + "\n")


    if config.enable_head and robot.head_motors:
        print("\n👁️ Head Control:")
        print(f"    </>: Head Motor 1 +/- (head_motor_1)")
        print(f"    ,/.: Head Motor 2 +/- (head_motor_2)")
        print(f"    ?: Head reset to zero position")

    if config.enable_left_arm and robot.left_arm_motors:
        print("\n🦾 Left Arm Control:")
        print("   Joint Control:")
        print(f"    Q/E: Shoulder Pan +/- (shoulder_pan)")
        print(f"    R/F: Wrist Roll +/- (wrist_roll)")
        print(f"    T/G: Gripper +/- (gripper)")
        print(f"    Z/X: Pitch +/- (pitch)")
        print("   Position Control:")
        print(f"    W/S: X-axis +/- (x movement)")
        print(f"    A/D: Y-axis +/- (y movement)")
        print("   Special Functions:")
        print(f"    C: Reset to zero position")
        print(f"    Y: Execute rectangular trajectory")

    if config.enable_right_arm and robot.right_arm_motors:
        print("\n🦾 Right Arm Control:")
        print("   Joint Control:")
        print(f"    7/9: Shoulder Pan +/- (shoulder_pan)")
        print(f"    /*: Wrist Roll +/- (wrist_roll)")
        print(f"    +/-: Gripper +/- (gripper)")
        print(f"    1/3: Pitch +/- (pitch)")
        print("   Position Control:")
        print(f"    8/2: X-axis +/- (x movement)")
        print(f"    4/6: Y-axis +/- (y movement)")
        print("   Special Functions:")
        print(f"    0: Reset to zero position")
        print(f"    Y: Execute rectangular trajectory")

    if config.enable_base and robot.base_motors:
        print("\n🛞 Base Control (Omni-directional):")
        print("   Movement:")
        print(f"    i: 前进 (Forward)")
        print(f"    k: 后退 (Backward)")
        print(f"    j: 左移 (Strafe Left)")
        print(f"    l: 右移 (Strafe Right)")
        print("   Rotation:")
        print(f"    u: 逆时针旋转 (Rotate CCW)")
        print(f"    o: 顺时针旋转 (Rotate CW)")
        print("   Speed Control:")
        print(f"    n: 加速 (Speed Up, 档位+1)")
        print(f"    m: 减速 (Speed Down, 档位-1)")
        print("   Special Functions:")
        print(f"    b: 停止并退出 (Quit)")


    print("\n" + "=" * 50)
    print("🎮 Control started! Use above keys to control robot")
    print("=" * 80 + "\n")


def calibration_issues(name, saved, stored, current, is_position_motor):
    issues = []
    for field in ('id', 'homing_offset', 'range_min', 'range_max'):
        if getattr(saved, field) != getattr(stored, field):
            issues.append(f'{name}: 文件与舵机的 {field} 不一致，需要核对校准')
    if is_position_motor:
        low, high = saved.range_min, saved.range_max
        if not 0 <= low < high <= 4095:
            issues.append(f'{name}: 限位无效 [{low}, {high}]')
        elif high - low < 32:
            issues.append(f'{name}: 保存范围只有 {high-low} 个刻度 [{low}, {high}]，需要重新核对活动范围')
        if not low <= current <= high:
            issues.append(f'{name}: 当前位置 {current} 超出保存范围 [{low}, {high}]')
    return issues


def prepare_teleop_connection(robot):
    """Connect/read first; reconstruct missing software metadata from device registers.

    This does not sweep joints, establish new mechanical limits, or write EEPROM.
    Hardware readiness is checked separately before any torque enable.
    """
    issues, recovered, snapshot = [], {}, {}
    for bus in (robot.bus1, robot.bus2):
        if bus is None:
            continue
        bus.connect()
        stored = bus.read_calibration()
        if not bus.calibration:
            bus.calibration = stored
            recovered.update(stored)
        missing = set(bus.motors) - set(bus.calibration)
        if missing:
            raise RuntimeError(f'校准文件缺少关节 {sorted(missing)}；不会覆盖现有文件')
        for name in bus.motors:
            current = bus.read('Present_Position', name, normalize=False)
            torque = bus.read('Torque_Enable', name, normalize=False)
            mode = bus.read('Operating_Mode', name, normalize=False)
            is_position_motor = name not in robot.base_motors
            snapshot[name] = {'position_raw': current, 'torque_enabled': torque, 'mode': mode}
            if torque:
                issues.append(f'{name}: 已使能，请先退出其他控制程序')
            expected_mode = 0 if is_position_motor else 1
            if mode != expected_mode:
                issues.append(f'{name}: 模式为 {mode}，预期 {expected_mode}，本次不会自动改写')
            issues.extend(calibration_issues(name, bus.calibration[name], stored[name], current, is_position_motor))
    if recovered:
        if robot.calibration_fpath.exists():
            raise RuntimeError(f'校准文件存在但未正确载入：{robot.calibration_fpath}；保留文件并停止')
        robot.calibration.update(recovered)
        robot._save_calibration()
        print(f'已从舵机现有零偏/限位恢复软件校准登记：{robot.calibration_fpath}')
        print('此恢复不代表已完成新的物理校准；保存范围异常会在启动时提示。')
    return snapshot, issues


def enable_at_current_pose(robot, snapshot):
    # Seed every goal before enabling any actuator; never enable a stale goal of zero.
    for bus in (robot.bus1, robot.bus2):
        if bus is None:
            continue
        for name in bus.motors:
            is_wheel = name in robot.base_motors
            reg = 'Goal_Velocity' if is_wheel else 'Goal_Position'
            target = 0 if is_wheel else bus.read('Present_Position', name, normalize=False)
            if not is_wheel and abs(target - snapshot[name]['position_raw']) > 3:
                raise RuntimeError(f'{name}: 检查后位置发生变化，请坐稳/固定机械臂后重试')
            bus.write(reg, name, target, normalize=False)
            if bus.read(reg, name, normalize=False) != target:
                raise RuntimeError(f'{name}: 启动目标读回不一致')
    for bus in (robot.bus1, robot.bus2):
        if bus is not None:
            bus.enable_torque()


def startup_blockers(issues):
    # The operator explicitly requested manual testing despite stored range warnings.
    # Keep configuration mismatches, invalid ranges, modes and existing controllers distinct.
    return [issue for issue in issues
            if '超出保存范围' not in issue and '保存范围只有' not in issue]


"""Shutdown helper for this Feetech STS3215 teleop setup; never enables motors."""


def shutdown_robot(robot):
    """Attempt every motor, verify torque registers, and close every port.

    A servo error in a valid reply is preserved as a diagnostic. It must not
    prevent remaining motors from being disabled or replace the original error.
    """
    report = {'motors': [], 'diagnostics': [], 'ports_closed': True}
    try:
        robot.stop_base()
    except Exception as exc:
        report['diagnostics'].append(f'底盘停止命令: {exc}')

    buses = [bus for bus in (robot.bus1, robot.bus2)
             if bus is not None and bus.is_connected]

    def disable(bus, name, row):
        try:
            bus.write('Torque_Enable', name, 0, normalize=False, num_retry=1)
        except Exception as exc:
            row['diagnostics'].append(f'关闭回报: {exc}')

    def verify(bus, motor, row):
        try:
            # STS3215 Torque_Enable is one byte at address 40. The SDK exposes
            # both communication success and servo fault bits without throwing.
            if motor.model != 'sts3215':
                raise RuntimeError(f'未支持的读回型号: {motor.model}')
            value, comm, error = bus.packet_handler.read1ByteTxRx(bus.port_handler, motor.id, 40)
            row.update(torque_raw=int(value) if comm == 0 else None,
                       read_comm=int(comm), servo_error=int(error))
            if comm != 0:
                row['diagnostics'].append(f'力矩读回通信失败: {comm}')
            if error:
                row['diagnostics'].append(f'力矩读回仍带舵机错误标志: {error}')
            row['confirmed_off'] = comm == 0 and value == 0
        except Exception as exc:
            row['confirmed_off'] = False
            row['diagnostics'].append(f'力矩读回失败: {exc}')

    pending = []
    try:
        # Finish all off requests before verification/retries of individual IDs.
        for bus in buses:
            try:
                bus.port_handler.clearPort()
                bus.port_handler.is_using = False
            except Exception as exc:
                report['diagnostics'].append(f'清理串口缓冲: {exc}')
            for name, motor in bus.motors.items():
                row = {'name': name, 'id': motor.id, 'confirmed_off': False, 'diagnostics': []}
                report['motors'].append(row)
                pending.append((bus, name, motor, row))
                disable(bus, name, row)
        for bus, name, motor, row in pending:
            verify(bus, motor, row)
            if not row['confirmed_off']:
                disable(bus, name, row)
                verify(bus, motor, row)
    finally:
        for bus in buses:
            try:
                bus.port_handler.closePort()
                if bus.is_connected:
                    raise RuntimeError('关闭后串口仍显示连接')
            except Exception as exc:
                report['ports_closed'] = False
                report['diagnostics'].append(f'关闭串口失败: {exc}')
        for camera in getattr(robot, 'cameras', {}).values():
            try:
                camera.disconnect()
            except Exception as exc:
                report['diagnostics'].append(f'关闭摄像头失败: {exc}')
    report['all_torque_off'] = bool(report['motors']) and all(
        row['confirmed_off'] for row in report['motors'])
    return report


def main(robot_id=None, odom_log_dir=None, odom_hz=20.0, odom_source="wheel", check_only=False,
         imu_port="auto", imu_baud=115200):
    FPS = 20
    robot_config = XLerobotConfig(
        id=robot_id or "my_xlerobot_lab",
        port1='/dev/ttyACM1',
        port2='/dev/ttyACM0',
        enable_left_arm=False,
        enable_right_arm=False,
        enable_head=False,
        enable_base=True,
    )

    print("正在连接机器人并检查校准 (尚未使能)...")
    robot = None
    keyboard = None
    odom_file = None
    odom_samples = 0
    imu_sensor = None
    enable_attempted = False
    try:
        robot = XLerobot(robot_config)
        snapshot, issues = prepare_teleop_connection(robot)
        obs = robot.get_observation()
        print(f'✅ get_observation() 成功，读到 {len(obs)} 个观测字段；软件校准已登记。')
        if issues:
            print('校准/状态检查结果：')
            for issue in issues:
                print(f'  - {issue}')
        blockers = startup_blockers(issues)
        if check_only:
            print(json.dumps({'check_only': True, 'observation_ok': True,
                'calibration_file': str(robot.calibration_fpath), 'motion_ready': not issues,
                'startup_allowed': not blockers,
                'issues': issues, 'raw_snapshot': snapshot}, ensure_ascii=False))
            return 0
        if blockers:
            print('连接/配置仍有错误，尚未使能：' + '；'.join(blockers))
            return 2
        if issues:
            print('上述保存范围仅作提示，按操作者要求继续进入键盘控制。')
        # Verify the terminal and construct controllers before enabling actuators.
        keyboard = SSHKeyboard()
        if robot_config.enable_left_arm: left_arm = SimpleTeleopArm(SO101Kinematics(), LEFT_JOINT_MAP, obs, "left")
        if robot_config.enable_right_arm: right_arm = SimpleTeleopArm(SO101Kinematics(), RIGHT_JOINT_MAP, obs, "right")
        if robot_config.enable_head: head_control = SimpleHeadControl(obs)
        enable_attempted = True
        enable_at_current_pose(robot, snapshot)
        keyboard.connect()
        print_robot_status(robot)

        odom_period = 1.0 / odom_hz if odom_hz and odom_hz > 0 else None
        next_odom_time = time.time()
        gear_index = load_speed_gear(SPEED_CONFIG_PATH)
        previous_keys = set()
        last_gear_key_time = 0.0
        base_comm_failures = 0
        BASE_COMM_FAIL_LIMIT = 10
        if odom_period is not None:
            log_dir = Path(odom_log_dir) if odom_log_dir else Path(__file__).resolve().parents[1] / "outputs" / "odom"
            log_dir.mkdir(parents=True, exist_ok=True)
            odom_path = log_dir / f"xlerobot_odom_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
            odom_file = odom_path.open("w", encoding="utf-8")
            robot.reset_odometry()
            print(f"🧭 Odom logging enabled: {odom_path} ({odom_hz:.1f} Hz, source={odom_source})")
            if str(imu_port).strip().lower() in ("none", "off", "disabled", "false", "0"):
                print("🧭 IMU disabled; wheel-only odometry")
            else:
                try:
                    detection = detect_jy61p(
                        imu_port,
                        exclude_ports=(robot.config.port1, robot.config.port2),
                        baudrate=imu_baud,
                    )
                except Exception as exc:
                    detection = None
                    print(f"⚠️ JY61P detection failed: {exc}")
                if detection is None:
                    print("🧭 JY61P not detected; wheel-only odometry")
                else:
                    try:
                        imu_sensor = JY61PSensor(detection["port"], detection["baudrate"])
                        imu_sensor.start()
                        print(f"🧭 JY61P detected on {imu_sensor.port} @ {imu_sensor.baudrate} bps; IMU yaw correction enabled")
                    except Exception as exc:
                        imu_sensor = None
                        print(f"⚠️ JY61P failed to start: {exc}; wheel-only odometry")

        print("🎮 控制已启动 (按 'b' 退出)...")
        print(speed_gear_line(gear_index), flush=True)
        try:
            save_speed_gear(SPEED_CONFIG_PATH, gear_index)
        except Exception as exc:
            print(f"⚠️ 速度档位配置写入失败: {exc}")
        while True:
            pressed_keys = keyboard.get_pressed_keys()

            if robot.teleop_keys['quit'] in pressed_keys:
                print("退出程序...")
                break

            # n/m change the speed gear.  Debounce auto-repeat so one hold/press
            # does not flood the terminal or write the config file repeatedly.
            direction = 0
            if 'n' in pressed_keys and 'n' not in previous_keys:
                direction = 1
            elif 'm' in pressed_keys and 'm' not in previous_keys:
                direction = -1
            now = time.time()
            if direction and now - last_gear_key_time >= 0.25:
                last_gear_key_time = now
                new_index = max(0, min(len(SPEED_GEARS) - 1, gear_index + direction))
                if new_index != gear_index:
                    gear_index = new_index
                    try:
                        save_speed_gear(SPEED_CONFIG_PATH, gear_index)
                    except Exception as exc:
                        print(f"⚠️ 速度档位配置写入失败: {exc}")
                print(speed_gear_line(gear_index), flush=True)
            previous_keys = set(pressed_keys)

            action = {}
            if robot.config.enable_left_arm or robot.config.enable_head:
                left_key_state = {action: (key in pressed_keys) for action, key in LEFT_KEYMAP.items()}
                if robot.config.enable_left_arm:
                    if left_key_state.get('reset'): left_arm.move_to_zero_position(robot); continue
                    left_arm.handle_keys(left_key_state);
                    action.update(left_arm.p_control_action(robot))
                if robot.config.enable_head:
                    if '?' in pressed_keys: head_control.move_to_zero_position(robot); continue
                    head_control.handle_keys(left_key_state);
                    action.update(head_control.p_control_action(robot))
            if robot.config.enable_right_arm:
                right_key_state = {action: (key in pressed_keys) for action, key in RIGHT_KEYMAP.items()}
                if right_key_state.get('reset'): right_arm.move_to_zero_position(robot); continue
                right_arm.handle_keys(right_key_state);
                action.update(right_arm.p_control_action(robot))

            if robot.config.enable_base:
                vx, vy, omega = 0.0, 0.0, 0.0
                speed, rot_speed = SPEED_GEARS[gear_index]
                if 'i' in pressed_keys: vx += speed
                if 'k' in pressed_keys: vx -= speed
                if 'j' in pressed_keys: vy += speed
                if 'l' in pressed_keys: vy -= speed
                if 'u' in pressed_keys: omega += rot_speed
                if 'o' in pressed_keys: omega -= rot_speed
                action.update({"x.vel": vx, "y.vel": vy, "theta.vel": omega})

            robot.send_action(action)

            if odom_file is not None and time.time() >= next_odom_time:
                now = time.time()
                if odom_source == "command":
                    obs = {
                        "x.vel": action.get("x.vel", 0.0),
                        "y.vel": action.get("y.vel", 0.0),
                        "theta.vel": action.get("theta.vel", 0.0),
                    }
                    robot.last_base_velocity_source = "command"
                else:
                    obs = robot.get_observation()
                    if getattr(robot, "last_base_velocity_source", None) == "command_fallback":
                        base_comm_failures += 1
                        if base_comm_failures >= BASE_COMM_FAIL_LIMIT:
                            print("❌ 底盘舵机总线连续通信失败，已停止控制。请检查电池电压/电源开关和舵机总线接线后再重启。", flush=True)
                            try:
                                robot.send_action({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
                            except Exception:
                                pass
                            break
                    else:
                        base_comm_failures = 0
                imu_sample = imu_sensor.latest() if imu_sensor is not None else None
                odom_msg = robot.update_odometry(timestamp=now, observation=obs, imu=imu_sample)
                odom_msg["metadata"].update(
                    {
                        "command": {
                            "x.vel": action.get("x.vel", 0.0),
                            "y.vel": action.get("y.vel", 0.0),
                            "theta.vel": action.get("theta.vel", 0.0),
                        },
                        "pressed_keys": sorted(pressed_keys),
                    }
                )
                odom_file.write(json.dumps(odom_msg, ensure_ascii=False) + "\n")
                odom_samples += 1
                if odom_samples % 20 == 0:
                    odom_file.flush()
                next_odom_time = now + odom_period

            time.sleep(1.0 / FPS)

    except KeyboardInterrupt:
        print('收到中断，正在退出。')
        return 0
    except Exception as exc:
        print(f'启动/控制失败：{exc}')
        return 1
    finally:
        print("正在断开连接...")
        cleanup = None
        try:
            if odom_file is not None:
                try:
                    odom_file.flush()
                finally:
                    odom_file.close()
                print(f"🧭 Odom saved: {odom_samples} samples")
        finally:
            if imu_sensor is not None:
                try:
                    imu_sensor.close()
                except Exception as exc:
                    print(f"关闭 IMU 失败: {exc}")
            try:
                if robot is not None:
                    if enable_attempted:
                        cleanup = shutdown_robot(robot)
                        print("退出检查: " + json.dumps(cleanup, ensure_ascii=False))
                    else:
                        # Preflight/check-only path: never writes torque or EEPROM.
                        for bus in (robot.bus1, robot.bus2):
                            if bus is not None and bus.is_connected:
                                try:
                                    bus.port_handler.closePort()
                                except Exception as exc:
                                    print(f"关闭串口失败: {exc}")
            finally:
                if keyboard is not None:
                    keyboard.disconnect()
        if cleanup is not None:
            if cleanup['all_torque_off'] and cleanup['ports_closed']:
                print("已逐个确认全部舵机力矩关闭，串口已关闭。")
            else:
                print("退出检查不完整：部分舵机未确认关闭，请查看上面的具体结果。")
        else:
            print("已安全断开。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot_id", type=str)
    parser.add_argument('--check-only', action='store_true', help='Read calibration and observations without enabling motors')
    parser.add_argument("--odom-log-dir", type=str, default=None, help="Directory for JSONL odometry logs")
    parser.add_argument("--odom-hz", type=float, default=20.0, help="Odometry logging frequency; set <=0 to disable")
    parser.add_argument(
        "--odom-source",
        choices=["wheel", "command"],
        default="wheel",
        help="Use wheel feedback or command velocity for odom integration",
    )
    parser.add_argument(
        "--imu-port",
        type=str,
        default="auto",
        help="JY61P serial port; 'auto' auto-detects, 'none' disables IMU fusion",
    )
    parser.add_argument("--imu-baud", type=int, default=115200, help="JY61P baud rate (default 115200)")
    args = parser.parse_args()
    raise SystemExit(main(args.robot_id, odom_log_dir=args.odom_log_dir, odom_hz=args.odom_hz,
                         odom_source=args.odom_source, check_only=args.check_only,
                         imu_port=args.imu_port, imu_baud=args.imu_baud))
