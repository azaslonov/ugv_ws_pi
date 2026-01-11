"""Video source for capturing camera frames."""
import asyncio
import fractions
import threading
import time

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    from sensor_msgs.msg import Image as RosImage
    from sensor_msgs.msg import CompressedImage as RosCompressedImage
    ROS_MSGS_AVAILABLE = True
except Exception:
    ROS_MSGS_AVAILABLE = False

try:
    from av import VideoFrame
    AV_AVAILABLE = True
except ImportError:
    AV_AVAILABLE = False

try:
    from aiortc import MediaStreamTrack
    AIORTC_AVAILABLE = True
except ImportError:
    AIORTC_AVAILABLE = False
    # Dummy base class if aiortc not available
    class MediaStreamTrack:
        kind = "video"
        def stop(self):
            pass


class VideoSource:
    """Capture video from camera device for WebRTC streaming."""

    def __init__(
        self,
        device="/dev/video0",
        width=640,
        height=480,
        fps=30,
        add_timestamp=True,
        logger=None
    ):
        """
        Initialize video source.

        Args:
            device: Camera device path or index
            width: Frame width
            height: Frame height
            fps: Target frames per second
            add_timestamp: Whether to overlay timestamp on frames for latency measurement
            logger: Logger instance for messages
        """
        self._device = device
        self._width = width
        self._height = height
        self._fps = fps
        self._add_timestamp = add_timestamp
        self._logger = logger

        self._capture = None
        self._running = False
        self._frame = None
        self._lock = threading.Lock()
        self._frame_count = 0
        self._start_time = None

        if not CV2_AVAILABLE:
            if self._logger:
                self._logger.error("OpenCV not available for video capture")

    def start(self):
        """Start video capture."""
        if not CV2_AVAILABLE:
            return False

        try:
            # Try to open as device index if it's a number
            if isinstance(self._device, int):
                device_id = self._device
            elif self._device.startswith("/dev/video"):
                device_id = int(self._device.replace("/dev/video", ""))
            else:
                device_id = 0

            self._capture = cv2.VideoCapture(device_id)

            if not self._capture.isOpened():
                if self._logger:
                    self._logger.error(f"Failed to open camera: {self._device}")
                return False

            # Set capture properties
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            self._capture.set(cv2.CAP_PROP_FPS, self._fps)

            self._running = True
            self._start_time = time.time()
            self._frame_count = 0

            if self._logger:
                actual_w = self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)
                actual_h = self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
                actual_fps = self._capture.get(cv2.CAP_PROP_FPS)
                self._logger.info(
                    f"Camera started: {actual_w}x{actual_h} @ {actual_fps}fps"
                )

            return True

        except Exception as e:
            if self._logger:
                self._logger.error(f"Error starting camera: {e}")
            return False

    def stop(self):
        """Stop video capture."""
        self._running = False
        if self._capture:
            self._capture.release()
            self._capture = None

    def get_frame(self):
        """
        Get the latest frame.

        Returns:
            numpy array of frame or None if not available
        """
        if not self._capture or not self._running:
            return None

        ret, frame = self._capture.read()
        if ret:
            self._frame_count += 1
            if self._add_timestamp:
                frame = self._add_timestamp_overlay(frame)
            return frame
        return None

    def _add_timestamp_overlay(self, frame):
        """
        Add timestamp overlay to frame for latency measurement.

        The timestamp is encoded as a small bar code in the top-left corner
        that can be read by the client.

        Args:
            frame: Input frame (BGR format)

        Returns:
            Frame with timestamp overlay
        """
        if not CV2_AVAILABLE or frame is None:
            return frame

        # Get current timestamp in milliseconds
        timestamp_ms = int(time.time() * 1000)

        # Draw timestamp as text (visible to user)
        text = str(timestamp_ms)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        color = (0, 255, 0)  # Green

        # Add background rectangle for better readability
        (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        cv2.rectangle(frame, (5, 5), (15 + text_width, 15 + text_height), (0, 0, 0), -1)

        # Draw text
        cv2.putText(frame, text, (10, 10 + text_height), font, font_scale, color, thickness)

        # Draw binary-encoded timestamp as colored bars (machine-readable)
        # This creates a small barcode-like pattern in the top-right corner
        bar_width = 3
        bar_height = 20
        x_offset = frame.shape[1] - (13 * bar_width) - 5
        y_offset = 5

        # Encode last 13 digits as bars (enough for millisecond timestamp)
        timestamp_str = str(timestamp_ms)[-13:].zfill(13)

        for i, digit in enumerate(timestamp_str):
            # Use grayscale encoding: digit * 25 gives values 0-225
            gray_value = int(digit) * 25
            color_bar = (gray_value, gray_value, gray_value)
            x = x_offset + (i * bar_width)
            cv2.rectangle(frame, (x, y_offset), (x + bar_width - 1, y_offset + bar_height), color_bar, -1)

        return frame

    def get_frame_rgb(self):
        """
        Get the latest frame in RGB format.

        Returns:
            numpy array of frame in RGB or None
        """
        frame = self.get_frame()
        if frame is not None and CV2_AVAILABLE:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None

    @property
    def fps(self):
        """Return configured FPS."""
        return self._fps

    @property
    def width(self):
        """Return configured width."""
        return self._width

    @property
    def height(self):
        """Return configured height."""
        return self._height

    @property
    def is_running(self):
        """Return whether capture is running."""
        return self._running


class VideoStreamTrack(MediaStreamTrack):
    """
    Video stream track for WebRTC.

    This class provides frames from the VideoSource in a format
    suitable for aiortc MediaStreamTrack.
    """

    kind = "video"

    def __init__(self, video_source, logger=None):
        """
        Initialize video stream track.

        Args:
            video_source: VideoSource instance
            logger: Logger instance
        """
        super().__init__()  # Initialize MediaStreamTrack base class
        self._source = video_source
        self._logger = logger
        self._timestamp = 0
        self._time_base = fractions.Fraction(1, 90000)
        self._started = False

    async def recv(self):
        """
        Receive next video frame.

        Returns:
            VideoFrame or None
        """
        if not AV_AVAILABLE or not NUMPY_AVAILABLE:
            await asyncio.sleep(1.0 / self._source.fps)
            return None

        # Start video source on first recv if not already started
        if not self._started:
            if not self._source.is_running:
                self._source.start()
            self._started = True

        # Get frame from camera
        frame_rgb = self._source.get_frame_rgb()

        if frame_rgb is None:
            # Return a black frame if camera not available
            frame_rgb = np.zeros(
                (self._source.height, self._source.width, 3),
                dtype=np.uint8
            )

        # Create VideoFrame
        frame = VideoFrame.from_ndarray(frame_rgb, format="rgb24")

        # Set timestamp
        frame.pts = self._timestamp
        frame.time_base = self._time_base
        self._timestamp += int(90000 / self._source.fps)

        # Sleep to maintain frame rate
        await asyncio.sleep(1.0 / self._source.fps)

        return frame

    def stop(self):
        """Stop the video track."""
        pass


def create_test_pattern(width=640, height=480):
    """
    Create a test pattern frame for testing without camera.

    Args:
        width: Frame width
        height: Frame height

    Returns:
        numpy array with test pattern
    """
    if not NUMPY_AVAILABLE:
        return None

    # Create a simple color bar test pattern
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    bar_width = width // 8

    colors = [
        (255, 255, 255),  # White
        (255, 255, 0),    # Yellow
        (0, 255, 255),    # Cyan
        (0, 255, 0),      # Green
        (255, 0, 255),    # Magenta
        (255, 0, 0),      # Red
        (0, 0, 255),      # Blue
        (0, 0, 0),        # Black
    ]

    for i, color in enumerate(colors):
        x_start = i * bar_width
        x_end = (i + 1) * bar_width
        frame[:, x_start:x_end] = color

    return frame


class RosImageVideoSource:
    """Capture video frames from a ROS 2 image topic.

    Supports both `sensor_msgs/msg/Image` and `sensor_msgs/msg/CompressedImage`.
    This is useful for simulation (e.g., TurtleBot3 in Gazebo) where there is no
    `/dev/video0` camera device.
    """

    def __init__(
        self,
        node,
        image_topic="/camera/image_raw",
        compressed=False,
        width=640,
        height=480,
        fps=30,
        add_timestamp=True,
        logger=None,
    ):
        self._node = node
        self._image_topic = image_topic
        self._compressed = compressed
        self._width = width
        self._height = height
        self._fps = fps
        self._add_timestamp = add_timestamp
        self._logger = logger

        self._subscription = None
        self._running = False
        self._latest_bgr = None
        self._lock = threading.Lock()
        self._warned_encoding = set()

        if not ROS_MSGS_AVAILABLE and self._logger:
            self._logger.error("sensor_msgs not available; cannot subscribe to ROS image topics")
        if not NUMPY_AVAILABLE and self._logger:
            self._logger.error("numpy not available; cannot decode ROS image messages")

    def start(self):
        if self._running:
            return True
        if not ROS_MSGS_AVAILABLE or not NUMPY_AVAILABLE:
            return False

        try:
            msg_type = RosCompressedImage if self._compressed else RosImage
            self._subscription = self._node.create_subscription(
                msg_type,
                self._image_topic,
                self._on_msg,
                10,
            )
            self._running = True
            if self._logger:
                self._logger.info(
                    f"ROS video source started: topic={self._image_topic} type={'CompressedImage' if self._compressed else 'Image'}"
                )
            return True
        except Exception as exc:
            if self._logger:
                self._logger.error(f"Failed to subscribe to image topic '{self._image_topic}': {exc}")
            return False

    def stop(self):
        self._running = False
        if self._subscription is not None:
            try:
                self._node.destroy_subscription(self._subscription)
            except Exception:
                pass
            self._subscription = None

    @property
    def is_running(self):
        return self._running

    @property
    def fps(self):
        return self._fps

    @property
    def width(self):
        return self._width

    @property
    def height(self):
        return self._height

    def _on_msg(self, msg):
        if not NUMPY_AVAILABLE:
            return
        try:
            if self._compressed:
                if not CV2_AVAILABLE:
                    if self._logger:
                        self._logger.error("OpenCV not available; cannot decode CompressedImage")
                    return
                data = np.frombuffer(msg.data, dtype=np.uint8)
                bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if bgr is None:
                    return
            else:
                # Handle the most common encodings without cv_bridge
                encoding = (msg.encoding or "").lower()
                height = int(msg.height)
                width = int(msg.width)

                if encoding in ("rgb8", "bgr8"):
                    channels = 3
                    arr = np.frombuffer(msg.data, dtype=np.uint8)
                    bgr = arr.reshape((height, width, channels))
                    if encoding == "rgb8" and CV2_AVAILABLE:
                        bgr = cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR)
                    elif encoding == "rgb8" and not CV2_AVAILABLE:
                        # Manual RGB->BGR swap
                        bgr = bgr[:, :, ::-1]
                elif encoding == "mono8":
                    arr = np.frombuffer(msg.data, dtype=np.uint8)
                    gray = arr.reshape((height, width))
                    if CV2_AVAILABLE:
                        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    else:
                        bgr = np.repeat(gray[:, :, None], 3, axis=2)
                else:
                    if encoding not in self._warned_encoding and self._logger:
                        self._warned_encoding.add(encoding)
                        self._logger.warning(
                            f"Unsupported Image encoding '{msg.encoding}'. Use /compressed or publish rgb8/bgr8/mono8."
                        )
                    return

            # Resize to configured output dimensions if needed
            if CV2_AVAILABLE and (bgr.shape[1] != self._width or bgr.shape[0] != self._height):
                bgr = cv2.resize(bgr, (self._width, self._height), interpolation=cv2.INTER_AREA)

            if self._add_timestamp and CV2_AVAILABLE:
                # Reuse existing overlay implementation
                bgr = VideoSource._add_timestamp_overlay(self, bgr)

            with self._lock:
                self._latest_bgr = bgr

        except Exception as exc:
            if self._logger:
                self._logger.debug(f"Error processing image message: {exc}")

    def get_frame(self):
        with self._lock:
            if self._latest_bgr is None:
                return None
            return self._latest_bgr.copy()

    def get_frame_rgb(self):
        frame = self.get_frame()
        if frame is None:
            return None
        if CV2_AVAILABLE:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Manual BGR->RGB swap
        return frame[:, :, ::-1]
