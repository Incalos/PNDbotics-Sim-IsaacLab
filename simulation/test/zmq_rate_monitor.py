import zmq
import sys
import cv2
import numpy as np
import time
from collections import deque
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
from utils.shared_memory import EncodedImage

PORTS = [55555, 55556, 55557]
HOST = "127.0.0.1"
URLS = [f"tcp://{HOST}:{p}" for p in PORTS]


class FPSCounter:
    def __init__(self, max_samples=60):
        self.timestamps = deque(maxlen=max_samples)

    def tick(self):
        self.timestamps.append(time.perf_counter())

    def get_fps(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        time_diff = self.timestamps[-1] - self.timestamps[0]
        if time_diff <= 0:
            return 0.0
        return (len(self.timestamps) - 1) / time_diff


def main():
    context = zmq.Context()
    sockets = []
    poller = zmq.Poller()

    for url in URLS:
        socket = context.socket(zmq.SUB)
        socket.connect(url)
        socket.setsockopt_string(zmq.SUBSCRIBE, "")
        socket.setsockopt(zmq.RCVHWM, 1)
        socket.setsockopt(zmq.LINGER, 0)
        sockets.append(socket)
        poller.register(socket, zmq.POLLIN)
        print(f"[SUB] Connected to {url}")

    fps_counters = [FPSCounter(max_samples=60) for _ in URLS]
    latest_images = [None for _ in URLS]
    window_name = "ZMQ Multi-Camera Subscriber"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("[SUB] Listening for images... (Press 'q' to quit)")

    try:
        while True:
            socks = dict(poller.poll(timeout=100))

            for i, sock in enumerate(sockets):
                if sock in socks and socks[sock] == zmq.POLLIN:
                    while True:
                        try:
                            blob = sock.recv(flags=zmq.NOBLOCK)
                            frame = EncodedImage.from_wire(blob)
                            img = frame.decode()
                            if img is not None:
                                latest_images[i] = img
                                fps_counters[i].tick()
                        except zmq.Again:
                            break
                        except Exception as e:
                            print(f"[SUB] Error decoding port {PORTS[i]}: {e}")
                            break

            valid_images = []
            for i, img in enumerate(latest_images):
                if img is not None:
                    display_img = img.copy()
                    fps = fps_counters[i].get_fps()
                    text = f"Port: {PORTS[i]} | FPS: {fps:.1f}"
                    cv2.putText(display_img, text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3, cv2.LINE_AA)
                    valid_images.append(display_img)
                else:
                    h, w = 480, 640
                    if any(im is not None for im in latest_images):
                        ref_img = next(im for im in latest_images if im is not None)
                        h, w = ref_img.shape[:2]
                    placeholder = np.zeros((h, w, 3), dtype=np.uint8)
                    text = f"Port: {PORTS[i]} | Waiting..."
                    cv2.putText(placeholder, text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
                    valid_images.append(placeholder)

            if valid_images:
                max_width = max(im.shape[1] for im in valid_images)
                resized_images = []
                for im in valid_images:
                    if im.shape[1] != max_width:
                        scale = max_width / im.shape[1]
                        new_h = int(im.shape[0] * scale)
                        im = cv2.resize(im, (max_width, new_h))
                    resized_images.append(im)

                combined = np.vstack(resized_images)
                cv2.imshow(window_name, combined)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[SUB] Interrupted by user.")
    finally:
        for sock in sockets:
            sock.close()
        context.term()
        cv2.destroyAllWindows()
        print("[SUB] Stopped.")


if __name__ == "__main__":
    main()
