import time
from pndbotics_sdk_py.core.channel import (
    ChannelSubscriber,
    ChannelFactoryInitialize,
)
from pndbotics_sdk_py.idl.default import (
    pnd_adam_msg_dds__LowState_,
    pnd_adam_msg_dds__HandState_,
)
from pndbotics_sdk_py.idl.pnd_adam.msg.dds_ import (
    LowState_,
    HandState_,
)

N_MOTORS = 19
FREQ_SAMPLE_INTERVAL = 1.0

_lowstate_count = 0
_handstate_count = 0


def _on_lowstate(msg):
    global _lowstate_count
    _lowstate_count += 1


def _on_handstate(msg):
    global _handstate_count
    _handstate_count += 1


def main():
    print("Initializing DDS Frequency Monitor...")
    ChannelFactoryInitialize(0, "lo")

    pnd_adam_msg_dds__LowState_(N_MOTORS)
    lowstate_sub = ChannelSubscriber("rt/adam_u/lowstate", LowState_)
    lowstate_sub.Init(_on_lowstate, 10)

    pnd_adam_msg_dds__HandState_()
    handstate_sub = ChannelSubscriber("rt/adam_u/handstate", HandState_)
    handstate_sub.Init(_on_handstate, 10)

    print("Monitoring DDS frequency (Press Ctrl+C to exit)...")

    global _lowstate_count, _handstate_count
    _lowstate_count = 0
    _handstate_count = 0
    last_freq_time = time.perf_counter()

    try:
        while True:
            time.sleep(FREQ_SAMPLE_INTERVAL)
            now = time.perf_counter()
            elapsed = now - last_freq_time

            lowstate_freq = _lowstate_count / elapsed
            handstate_freq = _handstate_count / elapsed

            _lowstate_count = 0
            _handstate_count = 0
            last_freq_time = now

            print(f"[Monitor] lowstate={lowstate_freq:.1f} Hz  |  handstate={handstate_freq:.1f} Hz")

    except KeyboardInterrupt:
        print("\nMonitoring stopped by user.")


if __name__ == "__main__":
    main()
