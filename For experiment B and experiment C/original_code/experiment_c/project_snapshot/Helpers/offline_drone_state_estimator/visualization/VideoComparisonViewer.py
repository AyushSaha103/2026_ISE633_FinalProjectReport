"""Concatenated frame viewing, webcam/video demos, capture, and motion overlays.

Run: python -m Helpers.offline_drone_state_estimator.visualization.VideoComparisonViewer"""

import cv2
import numpy as np
import sys
import time
from Helpers.offline_drone_state_estimator.tracking.ImageColorEdgeTransforms import (
    computeSobelMagnitudeFrame,
    convertFrameToDisplayPixels,
    normalizeFrameColorChannels,
    normalizedChannelMean,
    normalizedChannelStdDev,
)


defaultCameraIndex = 0


cameraBackend = 'auto'


frameWidth, frameHeight = 640, 480


cameraFps = 30.0


fallbackFps = 30.0


def _enableDisplayScaling():
    """Use physical pixels for both Windows monitor queries and GUI windows."""
    if sys.platform == "win32":
        import ctypes

        try:
            setContext = ctypes.windll.user32.SetThreadDpiAwarenessContext
            setContext.argtypes = [ctypes.c_void_p]
            setContext.restype = ctypes.c_void_p
            setContext(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2, before creating the window.
        except AttributeError:
            pass  # Older Windows releases do not provide per-thread DPI contexts.


def _screenWorkArea(position=None):
    """Return the target monitor's usable (left, top, width, height)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MonitorInfo(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                        ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]

        user32 = ctypes.windll.user32
        monitorFromPoint = user32.MonitorFromPoint
        monitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
        monitorFromPoint.restype = wintypes.HANDLE
        getMonitorInfo = user32.GetMonitorInfoW
        getMonitorInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(MonitorInfo)]
        getMonitorInfo.restype = wintypes.BOOL
        monitor = monitorFromPoint(wintypes.POINT(*(position or (0, 0))), 2)
        info = MonitorInfo()
        info.cbSize = ctypes.sizeof(info)
        if getMonitorInfo(monitor, ctypes.byref(info)):
            rect = info.rcWork
            return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top
    else:
        try:
            import tkinter
        except ImportError:
            pass
        else:
            try:
                root = tkinter.Tk()
                try:
                    root.withdraw()
                    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()
                finally:
                    root.destroy()
            except (RuntimeError, tkinter.TclError):
                pass
    return 0, 0, 1280, 720


class VideoComparisonViewer:
    """Display any number of named, synchronized frames in one OpenCV window.

    Call show({"Camera A": frameA, "Camera B": frameB, ...}) each iteration.
    Frames may be grayscale or BGR; floating-point images use the [0, 1]
    display range. Panels are fitted to the first frame's size. windowSize is
    an upper bound; the display fits the screen while preserving aspect ratio.
    """

    def __init__(self, windowName="Drone video comparison", *, showTitles=True,
                 windowSize=None, windowPosition=None):
        self.windowName = windowName
        self.showTitles = showTitles
        self.windowSize = windowSize
        self.windowPosition = windowPosition
        self.isOpen = False
        self._displaySize = None
        self._composite = None

    def compose(self, frames):
        """Build a labeled image without opening a window."""
        if not frames:
            raise ValueError("Supply at least one named frame.")
        panelHeight, panelWidth = next(iter(frames.values())).shape[:2]
        panels = [(self._makePanel(label, frame, panelHeight, panelWidth)
                   if self.showTitles else self._prepareFrame(frame, panelHeight, panelWidth))
                  for label, frame in frames.items()]
        return np.hstack(panels)

    @staticmethod
    def _prepareFrame(frame, panelHeight, panelWidth):
        """Convert display formats and fit mismatched panels without cropping."""
        frame = convertFrameToDisplayPixels(frame)
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.shape[:2] == (panelHeight, panelWidth):
            return frame

        height, width = frame.shape[:2]
        ratio = min(panelWidth / width, panelHeight / height)
        resized = cv2.resize(
            frame,
            (max(1, round(width * ratio)), max(1, round(height * ratio))),
            interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR,
        )
        panel = np.zeros((panelHeight, panelWidth, 3), dtype=np.uint8)
        top = (panelHeight - resized.shape[0]) // 2
        left = (panelWidth - resized.shape[1]) // 2
        panel[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
        return panel

    def _makePanel(self, label, frame, height, width):
        """Add a title above one display frame."""
        frame = self._prepareFrame(frame, height, width)
        title = np.full((36, width, 3), 28, dtype=np.uint8)
        cv2.putText(title, str(label), (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (240, 240, 240), 1, cv2.LINE_AA)
        return np.vstack((title, frame))

    def show(self, frames):
        composite = self.compose(frames)
        if not self.isOpen:
            _enableDisplayScaling()
            left, top, screenWidth, screenHeight = _screenWorkArea(self.windowPosition)
            # Reserve space for window borders/title bar as well as the taskbar.
            maxWidth = max(1, min(screenWidth - 64, int(screenWidth * 0.85)))
            maxHeight = max(1, min(screenHeight - 120, int(screenHeight * 0.85)))
            requestedWidth, requestedHeight = self.windowSize or (1600, 900)
            maxWidth, maxHeight = min(maxWidth, requestedWidth), min(maxHeight, requestedHeight)
            height, width = composite.shape[:2]
            scale = min(1.0, maxWidth / width, maxHeight / height)
            windowWidth, windowHeight = max(1, round(width * scale)), max(1, round(height * scale))
            self._displaySize = (windowWidth, windowHeight)
            x, y = self.windowPosition or (
                left + (screenWidth - windowWidth) // 2,
                top + (screenHeight - windowHeight - 64) // 2,
            )
            x = max(left, min(x, left + screenWidth - windowWidth - 32))
            y = max(top, min(y, top + screenHeight - windowHeight - 96))
            cv2.namedWindow(self.windowName, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
            # Bound the image buffer too: some HighGUI backends otherwise use
            # the native (potentially huge) image dimensions for window layout.
            cv2.moveWindow(self.windowName, x, y)
            cv2.resizeWindow(self.windowName, windowWidth, windowHeight)
            self.isOpen = True
        self._composite = composite
        self._renderDisplay()

    def _renderDisplay(self):
        """Letterbox explicitly; the Windows backend can stretch KEEP_RATIO images."""
        displayWidth, displayHeight = self._displaySize
        display = self._prepareFrame(self._composite, displayHeight, displayWidth)
        cv2.imshow(self.windowName, display)

    def isVisible(self):
        return self.isOpen and cv2.getWindowProperty(self.windowName, cv2.WND_PROP_VISIBLE) >= 1

    def pollKey(self, delayMs=1):
        """Return the pressed key, including R, or Q when the window closes."""
        key = cv2.waitKey(max(1, int(delayMs))) & 0xFF
        if not self.isVisible():
            return ord('q')
        # A still image also needs repainting after a resize or maximization.
        _, _, width, height = cv2.getWindowImageRect(self.windowName)
        if width > 0 and height > 0 and (width, height) != self._displaySize:
            self._displaySize = (width, height)
            self._renderDisplay()
        return key

    def wait(self, delayMs=1):
        """Pump window events; return False when the user exits."""
        return self.pollKey(delayMs) not in (27, ord("q"), ord("Q"))

    def close(self):
        if self.isOpen:
            # The user may already have closed the window using its title bar.
            try:
                cv2.destroyWindow(self.windowName)
            except cv2.error:
                pass
            self.isOpen = False
            self._composite = None


def processFrame(frame):
    """Build synchronized original, Sobel, and standardized-color panels."""
    return {
        "Original RGB": frame,
        "Sobel (grayscale)": computeSobelMagnitudeFrame(frame),
        f"RGB: mean {normalizedChannelMean:g}, std {normalizedChannelStdDev:g}": normalizeFrameColorChannels(frame),
    }


def playFrames(capture, viewer):
    """Process and display frames at the recording's playback rate."""
    fps = capture.get(cv2.CAP_PROP_FPS)
    framePeriod = 1.0 / fps if np.isfinite(fps) and fps > 0 else 1.0 / fallbackFps
    frameCount = 0
    while True:
        frameStart = time.perf_counter()
        success, frame = capture.read()
        if not success:
            if frameCount == 0:
                raise RuntimeError("Video contains no decodable frames.")
            break
        viewer.show(processFrame(frame))
        frameCount += 1
        remainingMs = round((framePeriod - (time.perf_counter() - frameStart)) * 1000)
        if not viewer.wait(remainingMs):
            break


def playVideo(videoPath):
    """Own the video capture and viewer, releasing both on exit or failure."""
    capture = cv2.VideoCapture(str(videoPath))
    viewer = VideoComparisonViewer()
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {videoPath}")
        print(f"Playing: {videoPath}\nPress Q or Escape to exit.")
        playFrames(capture, viewer)
    finally:
        capture.release()
        viewer.close()


def openWebcamCapture(cameraIndex=0, backendName='auto', *, requestedWidth=640,
                      requestedHeight=480, requestedFps=30):
    """Return a capture and its first valid frame, releasing failed backends."""
    backends = {'dshow': cv2.CAP_DSHOW, 'msmf': cv2.CAP_MSMF, 'default': cv2.CAP_ANY}
    if backendName == 'auto':
        backendNames = ['dshow', 'default'] if sys.platform == 'win32' else ['default']
    elif backendName in backends:
        backendNames = [backendName]
    else:
        raise ValueError('Camera backend must be auto, dshow, msmf, or default')
    for name in backendNames:
        capture = cv2.VideoCapture(cameraIndex, backends[name])
        accepted = False
        try:
            if not capture.isOpened():
                continue
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, requestedWidth)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, requestedHeight)
            capture.set(cv2.CAP_PROP_FPS, requestedFps)
            for _ in range(3):
                ok, imageFrame = capture.read()
                if ok and imageFrame is not None and imageFrame.size:
                    accepted = True
                    return capture, imageFrame
        except cv2.error:
            continue
        finally:
            if not accepted:
                capture.release()
    raise RuntimeError(f'Could not read webcam {cameraIndex}. Check the camera index and permissions.')


def openWebcam(camera=defaultCameraIndex):
    """Open the webcam demo's configured camera through the common utility."""
    return openWebcamCapture(camera, cameraBackend, requestedWidth=frameWidth,
                             requestedHeight=frameHeight, requestedFps=cameraFps)


def prepareCameraFrame(imageFrame, *, mirror=False, processScale=1.0):
    """Apply the same mirror-then-resize convention to each experiment frame."""
    if not np.isfinite(processScale) or not 0 < processScale <= 1:
        raise ValueError('processScale must be in (0, 1]')
    if mirror:
        imageFrame = cv2.flip(imageFrame, 1)
    if processScale != 1:
        imageFrame = cv2.resize(imageFrame, None, fx=processScale, fy=processScale,
                                interpolation=cv2.INTER_AREA)
    return imageFrame


def drawPointDisplacementArrows(imageFrame, pointPositions, displacements,
                                color=(0, 255, 0), vectorScale=3.0):
    """Draw measured previous-to-current displacements, clipped to the image."""
    height, width = imageFrame.shape[:2]
    valid = np.isfinite(displacements).all(axis=1) & (np.linalg.norm(displacements, axis=1) > .25)
    starts = np.rint(pointPositions[valid]).astype(int)
    ends = np.rint(np.clip(pointPositions[valid] + displacements[valid] * vectorScale,
                          (0, 0), (width - 1, height - 1))).astype(int)
    for start, end in zip(starts, ends):
        cv2.arrowedLine(imageFrame, tuple(start), tuple(end), color, 1, cv2.LINE_AA, tipLength=.3)


def renderCornerAndSobelMotionPanels(previousFrame, cornerTracking, sobelTracking,
                                     vectorScale=3.0):
    """Render both independent point sets on their common previous camera frame."""
    panels = []
    for trackingResult, pointColor in ((cornerTracking, (0, 255, 255)),
                                       (sobelTracking, (255, 180, 0))):
        panel = previousFrame.copy()
        drawPointDisplacementArrows(panel, trackingResult.previousPoints,
                                    trackingResult.displacements, vectorScale=vectorScale)
        for point in np.rint(trackingResult.previousPoints).astype(int):
            cv2.circle(panel, tuple(point), 1, pointColor, -1)
        panels.append(panel)
    return tuple(panels)


def drawPanelStatusText(imageFrame, textLines):
    """Draw the common three-line experiment header in place."""
    cv2.rectangle(imageFrame, (0, 0), (imageFrame.shape[1], 72), (0, 0, 0), -1)
    for lineIndex, line in enumerate(textLines):
        cv2.putText(imageFrame, line, (8, 20 + lineIndex * 22), cv2.FONT_HERSHEY_SIMPLEX,
                    .45, (255, 255, 255), 1, cv2.LINE_AA)


def runWebcamDemo(camera=defaultCameraIndex, frameLimit=0):
    """Show original RGB, Sobel edges, and normalized RGB from each webcam frame."""
    capture = None
    viewer = VideoComparisonViewer('Webcam: RGB | Sobel | normalized RGB')
    try:
        capture, pending = openWebcam(camera)
        print('Live webcam demo. Press Q or Escape to exit.')
        count = 0
        while not frameLimit or count < frameLimit:
            if pending is not None:
                frame, pending = pending, None
            else:
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise RuntimeError('Webcam stopped supplying frames.')
            viewer.show(processFrame(frame))
            count += 1
            if not viewer.wait(1):
                break
    finally:
        if capture is not None:
            capture.release()
        viewer.close()


def main():
    runWebcamDemo(defaultCameraIndex)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
