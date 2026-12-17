from __future__ import annotations

import ssl
import time
import socket
import asyncio
import fractions
import ipaddress
import threading
import subprocess

import numpy as np

from pathlib import Path
from collections import deque
from loguru import logger
from typing import Dict, List, Optional, Set
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, RTCRtpSender, VideoStreamTrack
from aiortc.contrib.media import MediaRelay
from av import VideoFrame
from camera_stream.camera_base import CameraBase

_CERT_DIR = Path(__file__).resolve().parent / "certificates"
CERT_PEM_PATH = (_CERT_DIR / "cert.pem").resolve()
KEY_PEM_PATH = (_CERT_DIR / "key.pem").resolve()

_VIDEO_CLOCK_RATE = 90000
_VIDEO_TIME_BASE = fractions.Fraction(1, _VIDEO_CLOCK_RATE)
_perf = time.perf_counter


def _get_lan_ips() -> List[str]:
    ips: List[str] = []
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            addr = info[4][0]
            try:
                ip = ipaddress.IPv4Address(addr)
                if not ip.is_loopback and not ip.is_link_local and addr not in ips:
                    ips.append(addr)
            except ValueError:
                pass
    except Exception:
        pass

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            addr = s.getsockname()[0]
            if addr not in ips:
                ips.append(addr)
    except Exception:
        pass

    try:
        import netifaces  # type: ignore

        for iface in netifaces.interfaces():
            addrs = netifaces.ifaddresses(iface)
            for entry in addrs.get(netifaces.AF_INET, []):
                addr = entry.get("addr", "")
                try:
                    ip = ipaddress.IPv4Address(addr)
                    if not ip.is_loopback and not ip.is_link_local and addr not in ips:
                        ips.append(addr)
                except ValueError:
                    pass
    except ImportError:
        pass

    return ips or ["127.0.0.1"]


def _get_actual_port(site) -> int:
    try:
        for srv in site._server.sockets:  # type: ignore[attr-defined]
            return srv.getsockname()[1]
    except Exception:
        pass
    try:
        return site._port  # type: ignore[attr-defined]
    except Exception:
        return 0


def _ensure_certificates() -> bool:
    if CERT_PEM_PATH.exists() and KEY_PEM_PATH.exists():
        return True

    _CERT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("[WebRTC Publisher] Certificates not found, attempting to generate self-signed certificate...")

    try:
        import datetime
        from cryptography import x509
        from cryptography.x509.oid import NameOID
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = issuer = x509.Name(
            [
                x509.NameAttribute(NameOID.COUNTRY_NAME, "CN"),
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, "WebRTC-Publisher"),
                x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
            ]
        )
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(datetime.datetime.utcnow())
            .not_valid_after(datetime.datetime.utcnow() + datetime.timedelta(days=3650))
            .add_extension(
                x509.SubjectAlternativeName(
                    [
                        x509.DNSName("localhost"),
                        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                    ]
                ),
                critical=False,
            )
            .sign(key, hashes.SHA256())
        )
        KEY_PEM_PATH.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.TraditionalOpenSSL,
                serialization.NoEncryption(),
            )
        )
        CERT_PEM_PATH.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        logger.info(f"[WebRTC Publisher] Certificate generated via cryptography: {CERT_PEM_PATH}")
        return True
    except ImportError:
        pass
    except Exception as e:
        logger.warning(f"[WebRTC Publisher] Failed to generate certificate via cryptography: {e}")

    try:
        cmd = [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(KEY_PEM_PATH),
            "-out",
            str(CERT_PEM_PATH),
            "-days",
            "3650",
            "-nodes",
            "-subj",
            "/C=CN/O=WebRTC-Publisher/CN=localhost",
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)
        logger.info(f"[WebRTC Publisher] Certificate generated via openssl: {CERT_PEM_PATH}")
        return True
    except FileNotFoundError:
        logger.warning("[WebRTC Publisher] openssl not found, falling back to HTTP mode (some browsers/mobile may block access)")
    except Exception as e:
        logger.warning(f"[WebRTC Publisher] Failed to generate certificate via openssl: {e}")

    return False


INDEX_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <title>XR Teleoperation WebRTC Camera Stream</title>
    <style>
        html, body {
            margin: 0; padding: 0; width: 100%; height: 100%;
            background-color: #000; overflow: hidden;
            font-family: Arial, sans-serif; color: #fff; touch-action: none;
        }
        #video {
            width: 100vw; height: 100vh; object-fit: fill;
            display: none; background-color: #000;
        }
        .start-overlay {
            position: fixed; top: 0; left: 0; width: 100%; height: 100%;
            background-color: #000; display: flex; justify-content: center;
            align-items: center; z-index: 999;
        }
        .start-btn {
            padding: 20px 50px; font-size: 28px; font-weight: bold;
            color: #fff; background: linear-gradient(135deg, #4CAF50, #2E7D32);
            border: none; border-radius: 12px; cursor: pointer;
            box-shadow: 0 8px 20px rgba(76,175,80,.4);
            transition: all .3s ease; letter-spacing: 1px;
        }
        .start-btn:hover { transform: translateY(-3px); box-shadow: 0 12px 25px rgba(76,175,80,.6); }
        .start-btn:active { transform: translateY(0); }
        .controls {
            position: absolute; top: 15px; left: 15px; z-index: 100;
            background: rgba(0,0,0,.6); padding: 10px 15px; border-radius: 8px;
            display: none; gap: 10px; align-items: center;
        }
        .controls select, .controls button {
            padding: 5px 10px; border: none; border-radius: 4px;
            cursor: pointer; font-size: 14px;
        }
        .controls button#start { background-color: #4CAF50; color: white; }
        .controls button#stop  { background-color: #f44336; color: white; display: none; }
        #fps-overlay {
            position: absolute; top: 15px; right: 15px; z-index: 100;
            background: rgba(0,0,0,.6); padding: 10px 15px; border-radius: 8px;
            font-size: 14px; display: none; text-align: right; line-height: 1.5;
        }
        .value { color: #4CAF50; font-weight: bold; }
        .warn  { color: #ffeb3b; }
        .bad   { color: #f44336; }
    </style>
</head>
<body>
    <div class="start-overlay" id="start-overlay">
        <button class="start-btn" id="start-ego">Start Ego-View</button>
    </div>
    <div class="controls" id="controls">
        <select id="camera"></select>
        <button id="start" onclick="start()">Start</button>
        <button id="stop"  onclick="stop()">Stop</button>
    </div>
    <div id="fps-overlay">
        Server FPS: <span id="server-fps" class="value">--</span><br>
        Client FPS: <span id="client-fps" class="value">--</span><br>
        Resolution: <span id="resolution" class="value">--</span>
    </div>
    <video id="video" autoplay playsinline webkit-playsinline muted></video>
    <script src="/client.js"></script>
    <script>
        document.getElementById('start-ego').addEventListener('click', function() {
            var isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);
            if (!isMobile) {
                var elem = document.documentElement;
                var req = elem.requestFullscreen || elem.webkitRequestFullscreen || elem.msRequestFullscreen;
                if (req) {
                    req.call(elem).then(enterEgoView).catch(enterEgoView);
                } else { enterEgoView(); }
            } else { enterEgoView(); }
        });

        function enterEgoView() {
            document.getElementById('start-overlay').style.display = 'none';
            document.getElementById('video').style.display = 'block';
            document.getElementById('controls').style.display = 'flex';
            if (typeof start === 'function') start();
        }

        document.addEventListener('fullscreenchange', handleFullscreenChange);
        document.addEventListener('webkitfullscreenchange', handleFullscreenChange);

        function handleFullscreenChange() {
            var isFs = document.fullscreenElement || document.webkitFullscreenElement;
            if (!isFs && document.getElementById('video').style.display === 'block') {
                if (typeof stop === 'function') stop();
                document.getElementById('video').style.display = 'none';
                document.getElementById('controls').style.display = 'none';
                document.getElementById('start-overlay').style.display = 'flex';
            }
        }
    </script>
</body>
</html>
"""

CLIENT_JS = """
var pc = null;
var fpsTimer = null;
var clientFpsCallbackId = null;
var clientFrameCount = 0;
var clientFps = 0;
var clientLastFpsTime = 0;

function getCamera() {
    var s = document.getElementById('camera');
    return s && s.value ? s.value : '';
}

function loadCameras() {
    fetch('/cameras')
        .then(r => r.json())
        .then(list => {
            var s = document.getElementById('camera');
            if (!s) return;
            s.innerHTML = '';
            list.forEach(function(n) {
                var o = document.createElement('option');
                o.value = n; o.textContent = n;
                s.appendChild(o);
            });
        })
        .catch(() => {});
}

window.addEventListener('load', loadCameras);

function onVideoFrame(now, metadata) {
    clientFrameCount++;
    if (clientLastFpsTime === 0) clientLastFpsTime = now;
    var elapsed = now - clientLastFpsTime;
    if (elapsed >= 1000) {
        clientFps = Math.round((clientFrameCount * 1000) / elapsed);
        clientFrameCount = 0;
        clientLastFpsTime = now;
        updateFpsDisplay();
    }
    var video = document.getElementById('video');
    if (video && video.requestVideoFrameCallback) {
        clientFpsCallbackId = video.requestVideoFrameCallback(onVideoFrame);
    }
}

function fetchServerStats() {
    fetch('/stats?camera=' + encodeURIComponent(getCamera()))
        .then(r => r.json())
        .then(data => {
            var sfpsEl = document.getElementById('server-fps');
            var cfpsEl = document.getElementById('client-fps');
            var resEl  = document.getElementById('resolution');
            if (sfpsEl) {
                var sfps = data.server_fps != null ? data.server_fps.toFixed(1) : '--';
                sfpsEl.textContent = sfps;
                sfpsEl.className = 'value' + getColorClass(data.server_fps, data.target_fps || 30);
            }
            if (cfpsEl) {
                cfpsEl.textContent = clientFps > 0 ? clientFps : '--';
                cfpsEl.className = 'value' + getColorClass(clientFps, data.target_fps || 30);
            }
            if (resEl && data.width && data.height) {
                resEl.textContent = data.width + 'x' + data.height;
            }
        })
        .catch(() => {});
}

function getColorClass(fps, target) {
    if (fps == null || fps <= 0) return '';
    if (fps >= target * 0.8) return '';
    if (fps >= target * 0.5) return ' warn';
    return ' bad';
}

function updateFpsDisplay() {
    var el = document.getElementById('client-fps');
    if (el) el.textContent = clientFps > 0 ? clientFps : '--';
}

function startFpsMonitoring() {
    var overlay = document.getElementById('fps-overlay');
    if (overlay) overlay.style.display = 'block';
    clientFrameCount = 0; clientFps = 0; clientLastFpsTime = 0;
    var video = document.getElementById('video');
    if (video && video.requestVideoFrameCallback) {
        clientFpsCallbackId = video.requestVideoFrameCallback(onVideoFrame);
    }
    fpsTimer = setInterval(fetchServerStats, 500);
}

function stopFpsMonitoring() {
    var overlay = document.getElementById('fps-overlay');
    if (overlay) overlay.style.display = 'none';
    if (fpsTimer) { clearInterval(fpsTimer); fpsTimer = null; }
    var video = document.getElementById('video');
    if (video && video.cancelVideoFrameCallback && clientFpsCallbackId != null) {
        video.cancelVideoFrameCallback(clientFpsCallbackId);
        clientFpsCallbackId = null;
    }
    clientFps = 0; clientFrameCount = 0; clientLastFpsTime = 0;
}

function negotiate() {
    pc.addTransceiver('video', { direction: 'recvonly' });
    return pc.createOffer()
        .then(offer => pc.setLocalDescription(offer))
        .then(() => new Promise(resolve => {
            if (pc.iceGatheringState === 'complete') { resolve(); return; }
            const check = () => {
                if (pc.iceGatheringState === 'complete') {
                    pc.removeEventListener('icegatheringstatechange', check);
                    resolve();
                }
            };
            pc.addEventListener('icegatheringstatechange', check);
        }))
        .then(() => {
            var offer = pc.localDescription;
            return fetch('/offer?camera=' + encodeURIComponent(getCamera()), {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ sdp: offer.sdp, type: offer.type, camera: getCamera() })
            });
        })
        .then(r => r.json())
        .then(answer => pc.setRemoteDescription(answer))
        .catch(e => alert(e));
}

function start() {
    var config = { sdpSemantics: 'unified-plan' };
    pc = new RTCPeerConnection(config);

    pc.addEventListener('track', evt => {
        if (evt.track.kind === 'video') {
            document.getElementById('video').srcObject = evt.streams[0];
        }
    });

    document.getElementById('start').style.display = 'none';
    negotiate();
    document.getElementById('stop').style.display = 'inline-block';
    startFpsMonitoring();
}

function stop() {
    document.getElementById('stop').style.display = 'none';
    document.getElementById('start').style.display = 'inline-block';
    stopFpsMonitoring();
    if (pc) { pc.close(); pc = null; }
}
"""


class _CameraTrack(VideoStreamTrack):

    kind = "video"

    def __init__(self, camera: CameraBase, fps: float) -> None:
        super().__init__()
        self._camera = camera
        self._target_fps = float(fps)
        self._interval = 1.0 / float(fps)
        self._origin: Optional[float] = None
        self._count = 0
        self._window: deque = deque()
        self._black: Optional[np.ndarray] = None

    def _black_frame(self) -> np.ndarray:
        h = self._camera.frame_height or 720
        w = self._camera.frame_width or 1280
        if self._black is None or self._black.shape[0] != h or self._black.shape[1] != w:
            self._black = np.zeros((h, w, 3), dtype=np.uint8)
        return self._black

    async def recv(self):
        loop = asyncio.get_event_loop()
        if self._origin is None:
            self._origin = loop.time()

        self._count += 1
        target = self._origin + self._count * self._interval
        now = loop.time()
        if target > now:
            await asyncio.sleep(target - now)

        image = self._camera.read_frame()
        if image is None:
            image = self._black_frame()

        frame = VideoFrame.from_ndarray(image, format="bgr24")
        elapsed = loop.time() - self._origin
        frame.pts = int(elapsed * _VIDEO_CLOCK_RATE)
        frame.time_base = _VIDEO_TIME_BASE

        stamp = _perf()
        window = self._window
        window.append(stamp)
        cutoff = stamp - 1.0
        while window and window[0] < cutoff:
            window.popleft()
        self._camera.webrtc_server_fps = (len(window) - 1) / (stamp - window[0]) if len(window) > 1 else 0.0
        return frame


class WebRTCPublisherManager:

    def __init__(self) -> None:
        self._cameras: Dict[str, CameraBase] = {}
        self._fps: Dict[str, float] = {}
        self._sources: Dict[str, _CameraTrack] = {}
        self._relay: Optional[MediaRelay] = None
        self._pcs: Set = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._runner = None
        self._site = None
        self._host = "0.0.0.0"
        self._port = 0
        self._started = False

    def add_camera(self, camera: CameraBase, fps: float) -> None:
        if not camera.enable_webrtc:
            return
        self._cameras[camera.camera_name] = camera
        self._fps[camera.camera_name] = fps
        if camera.webrtc_host:
            self._host = camera.webrtc_host
        if camera.webrtc_port:
            self._port = camera.webrtc_port

    def start(self) -> bool:
        if self._started or not self._cameras:
            return False
        self._started = True
        self._thread = threading.Thread(target=self._serve, daemon=True, name="webrtc")
        self._thread.start()
        return True

    def stop(self) -> None:
        if not self._started or self._loop is None:
            return

        async def _cleanup():
            for pc in list(self._pcs):
                try:
                    await pc.close()
                except Exception:
                    pass
            self._pcs.clear()
            if self._site is not None:
                await self._site.stop()
            if self._runner is not None:
                await self._runner.cleanup()

        try:
            future = asyncio.run_coroutine_threadsafe(_cleanup(), self._loop)
            future.result(timeout=3.0)
        except Exception:
            pass

        self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._started = False
        logger.info("[WebRTC Publisher] Server stopped")

    def _default_camera(self) -> str:
        return next(iter(self._sources), "")

    def _resolve_camera(self, request) -> str:
        name = request.query.get("camera")
        if name and name in self._sources:
            return name
        return self._default_camera()

    def _serve(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._relay = MediaRelay()

        for name, cam in self._cameras.items():
            self._sources[name] = _CameraTrack(cam, self._fps[name])

        app = web.Application()
        app.router.add_get("/", self._on_index)
        app.router.add_get("/client.js", self._on_client_js)
        app.router.add_get("/cameras", self._on_cameras)
        app.router.add_get("/stats", self._on_stats)
        app.router.add_post("/offer", self._on_offer)

        self._runner = web.AppRunner(app)
        self._loop.run_until_complete(self._runner.setup())

        ssl_context = None
        if _ensure_certificates():
            try:
                ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ssl_context.load_cert_chain(str(CERT_PEM_PATH), str(KEY_PEM_PATH))
            except Exception as e:
                logger.warning(f"[WebRTC Publisher] SSL init failed, falling back to HTTP: {e}")
                ssl_context = None

        self._site = web.TCPSite(
            self._runner,
            self._host,
            self._port,
            ssl_context=ssl_context,
        )
        self._loop.run_until_complete(self._site.start())

        actual_port = _get_actual_port(self._site) or self._port
        scheme = "https" if ssl_context else "http"

        lan_ips = _get_lan_ips()
        urls = [f"{scheme}://{ip}:{actual_port}" for ip in lan_ips]
        localhost_url = f"{scheme}://localhost:{actual_port}"
        if localhost_url not in urls:
            urls.insert(0, localhost_url)

        logger.info(f"[WebRTC Publisher] Server started | cameras: {len(self._sources)} | protocol: {scheme.upper()}")
        logger.info("[WebRTC Publisher] Access URLs (open in any browser on the same LAN):")
        for url in urls:
            logger.info(f"[WebRTC Publisher]   {url}")
        if ssl_context:
            logger.info("[WebRTC Publisher] Self-signed cert: on first visit, click 'Advanced' -> 'Proceed' to bypass the browser warning")
        else:
            logger.warning(
                "[WebRTC Publisher] HTTP mode: mobile browsers may block playback. " "Install cryptography (pip install cryptography) to enable HTTPS"
            )

        self._loop.run_forever()

    async def _on_index(self, request):
        return web.Response(text=INDEX_HTML, content_type="text/html")

    async def _on_client_js(self, request):
        return web.Response(text=CLIENT_JS, content_type="application/javascript")

    async def _on_cameras(self, request):
        return web.json_response(list(self._sources.keys()))

    async def _on_stats(self, request):
        name = self._resolve_camera(request)
        cam = self._cameras.get(name)
        if cam is None:
            return web.json_response({})
        return web.json_response(
            {
                "camera": name,
                "server_fps": round(cam.webrtc_server_fps, 2),
                "target_fps": self._fps.get(name, 30),
                "width": cam.frame_width,
                "height": cam.frame_height,
            }
        )

    def _prefer_codec(self, pc, sender, codec_name: str) -> None:
        try:
            capabilities = RTCRtpSender.getCapabilities("video")
            preferred = [c for c in capabilities.codecs if codec_name.lower() in c.mimeType.lower()]
            if not preferred:
                return
            for transceiver in pc.getTransceivers():
                if transceiver.sender is sender:
                    transceiver.setCodecPreferences(preferred)
        except Exception:
            pass

    async def _on_offer(self, request):
        params = await request.json()
        name = params.get("camera") or self._resolve_camera(request)
        if name not in self._sources:
            name = self._default_camera()

        source = self._sources[name]
        camera = self._cameras[name]

        pc = RTCPeerConnection()
        self._pcs.add(pc)

        @pc.on("connectionstatechange")
        async def _on_state():
            logger.debug(f"[WebRTC Publisher] [{name}] peer state -> {pc.connectionState}")
            if pc.connectionState in ("failed", "closed", "disconnected"):
                await pc.close()
                self._pcs.discard(pc)

        track = self._relay.subscribe(source)
        sender = pc.addTrack(track)
        self._prefer_codec(pc, sender, camera.webrtc_codec)

        await pc.setRemoteDescription(RTCSessionDescription(sdp=params["sdp"], type=params["type"]))
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return web.json_response(
            {
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type,
            }
        )
