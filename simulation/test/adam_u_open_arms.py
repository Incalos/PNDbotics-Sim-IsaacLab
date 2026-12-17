import sys
import math
import time
from pndbotics_sdk_py.core.channel import (
    ChannelPublisher,
    ChannelSubscriber,
    ChannelFactoryInitialize,
)
from pndbotics_sdk_py.idl.default import (
    pnd_adam_msg_dds__LowCmd_,
    pnd_adam_msg_dds__LowState_,
    pnd_adam_msg_dds__HandCmd_,
)
from pndbotics_sdk_py.idl.pnd_adam.msg.dds_ import (
    LowCmd_,
    LowState_,
    HandCmd_,
)

N_MOTORS = 19
N_HANDS = 12
DT = 0.0025
COARSE_THRESHOLD = 0.0005
CONVERGENCE_THRESHOLD = 0.02
CONVERGENCE_TIMEOUT = 10.0
CONVERGENCE_SUSTAIN = 0.5
MOVE_STEPS = 1200
CYCLE_PAUSE = 1.0

KP = (405.0, 405.0, 205.0, 9.0, 9.0, 18.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 18.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0)
KD = (6.1, 6.1, 4.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9)
OPEN_POS = (0.0, 0.0, 0.0, 0.7, -0.5, -1.6, 2.06, -1.65, -1.77, 0.32, 0.0, 0.0, -1.6, -2.06, 1.65, -1.77, 0.32, 0.0, 0.0)
ZERO_POS = (0.0,) * N_MOTORS
OPEN_HAND = (1000,) * N_HANDS
CLOSE_HAND = (0,) * N_HANDS

low_state = None
getstate_flag = False


def _on_lowstate(msg):
    global low_state, getstate_flag
    low_state = msg
    getstate_flag = True


def _precise_sleep(target: float) -> None:
    remaining = target - time.perf_counter()
    if remaining > COARSE_THRESHOLD:
        time.sleep(remaining - COARSE_THRESHOLD)
    while time.perf_counter() < target:
        pass


def _wait_for_state(timeout: float = 10.0) -> None:
    deadline = time.perf_counter() + timeout
    while not getstate_flag:
        if time.perf_counter() > deadline:
            print(f"Timeout: no low_state within {timeout}s")
            sys.exit(1)
        time.sleep(0.001)


def _back_to_zero(pub, cmd, hand_pub, hand_cmd) -> None:
    motors = [cmd.motor_cmd[i] for i in range(N_MOTORS)]

    for m, kp, kd in zip(motors, KP, KD):
        m.mode = 1
        m.q = 0.0
        m.tau = 0.0
        m.dq = 0.0
        m.kp = kp
        m.kd = kd

    for i in range(N_HANDS):
        hand_cmd.position[i] = 0

    pub.Write(cmd)
    hand_pub.Write(hand_cmd)
    print("  [Phase 1] Zero command sent (body + hands), waiting for convergence...")

    converge_start = None
    settle_start = time.perf_counter()
    last_print = settle_start
    next_time = time.perf_counter()

    while True:
        pub.Write(cmd)
        hand_pub.Write(hand_cmd)

        max_err = 0.0
        worst_joint = 0
        for i in range(N_MOTORS):
            err = abs(low_state.motor_state[i].q)
            if err > max_err:
                max_err = err
                worst_joint = i

        now = time.perf_counter()
        if now - last_print >= 0.5:
            print(f"    joint[{worst_joint:2d}] max_err={max_err:.4f} rad  elapsed={now - settle_start:.1f}s")
            last_print = now

        if max_err <= CONVERGENCE_THRESHOLD:
            if converge_start is None:
                converge_start = now
            elif now - converge_start >= CONVERGENCE_SUSTAIN:
                print(f"  [Phase 2] All joints converged (max_err={max_err:.4f} < {CONVERGENCE_THRESHOLD}, sustained {CONVERGENCE_SUSTAIN}s)")
                break
        else:
            converge_start = None

        if now - settle_start > CONVERGENCE_TIMEOUT:
            print(f"  [Phase 2] Convergence timeout ({CONVERGENCE_TIMEOUT}s), max_err={max_err:.4f}, proceeding")
            break

        next_time += DT
        _precise_sleep(next_time)


def _move_to(pub, cmd, hand_pub, hand_cmd, q_start, q_end, hand_target, steps, label=""):
    motors = [cmd.motor_cmd[i] for i in range(N_MOTORS)]
    hand_positions = hand_cmd.position

    for m, kp, kd in zip(motors, KP, KD):
        m.mode = 1
        m.dq = 0.0
        m.tau = 0.0
        m.kp = kp
        m.kd = kd

    hand_start = tuple(int(hand_positions[i]) for i in range(N_HANDS))
    next_time = time.perf_counter()

    for step in range(steps + 1):
        ratio = step / steps
        s = 0.5 - 0.5 * math.cos(math.pi * ratio)

        for m, qs, qe in zip(motors, q_start, q_end):
            m.q = qs + (qe - qs) * s

        for i in range(N_HANDS):
            hand_positions[i] = int(hand_start[i] + (hand_target[i] - hand_start[i]) * s)

        pub.Write(cmd)
        hand_pub.Write(hand_cmd)

        if step >= steps:
            break
        next_time += DT
        _precise_sleep(next_time)


def _run_demo(pub, cmd, hand_pub, hand_cmd):
    for i in range(N_HANDS):
        hand_cmd.position[i] = 0

    cycle = 0
    print("\nStarting continuous demo loop. Press Ctrl+C to stop.\n")

    try:
        while True:
            cycle += 1
            print(f"========== Cycle {cycle} ==========")

            current_q = tuple(low_state.motor_state[i].q for i in range(N_MOTORS))

            print("[1/2] Opening arms...")
            _move_to(pub, cmd, hand_pub, hand_cmd, current_q, OPEN_POS, OPEN_HAND, MOVE_STEPS, "open")

            print("[2/2] Returning to zero...")
            _move_to(pub, cmd, hand_pub, hand_cmd, OPEN_POS, ZERO_POS, CLOSE_HAND, MOVE_STEPS, "zero")

            print(f"Cycle {cycle} completed. Pausing for {CYCLE_PAUSE}s...\n")
            time.sleep(CYCLE_PAUSE)

    except KeyboardInterrupt:
        print("\n\n[Info] Demo loop interrupted by user. Stopping publisher safely.")


def main():
    input("Press Enter to start publisher...")
    ChannelFactoryInitialize(0, "lo")

    pub = ChannelPublisher("rt/adam_u/lowcmd", LowCmd_)
    pub.Init()
    cmd = pnd_adam_msg_dds__LowCmd_(N_MOTORS)

    hand_pub = ChannelPublisher("rt/adam_u/handcmd", HandCmd_)
    hand_pub.Init()
    hand_cmd = pnd_adam_msg_dds__HandCmd_()

    lowstate_sub = ChannelSubscriber("rt/adam_u/lowstate", LowState_)
    lowstate_sub.Init(_on_lowstate, 10)

    print("Waiting for low_state...")
    _wait_for_state()
    print("low_state received.")

    print("Initial return to zero...")
    _back_to_zero(pub, cmd, hand_pub, hand_cmd)

    print("Zero posture achieved.")
    _run_demo(pub, cmd, hand_pub, hand_cmd)


if __name__ == "__main__":
    main()
