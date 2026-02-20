#!/usr/bin/env python3
"""
QR Code Detection and Interpretation System
Uses RealSense camera and Jetson NX optimized vision

Features:
- RealSense camera integration with depth sensing
- Fast QR code detection using pyzbar/OpenCV
- Optional AI interpretation using local vision models
- Jetson NX optimizations (GPU acceleration where possible)
"""

import cv2
import numpy as np
import pyrealsense2 as rs
from pyzbar import pyzbar
from dataclasses import dataclass
from typing import Optional, List, Tuple
import time
import threading
import queue


@dataclass
class QRCode:
    """Represents a detected QR code"""
    data: str
    rect: Tuple[int, int, int, int]  # x, y, width, height
    polygon: List[Tuple[int, int]]
    center_3d: Optional[Tuple[float, float, float]] = None  # 3D position in meters
    confidence: float = 1.0
    timestamp: float = 0.0


class RealSenseCamera:
    """RealSense camera wrapper with optimized settings for QR detection"""

    def __init__(self, resolution: Tuple[int, int] = (640, 480), fps: int = 30):
        self.resolution = resolution
        self.fps = fps
        self.pipeline = None
        self.align = None
        self.depth_scale = None

    def start(self):
        """Initialize and start the RealSense pipeline"""
        self.pipeline = rs.pipeline()
        config = rs.config()

        # Configure streams - use RGB for QR detection, depth for 3D positioning
        config.enable_stream(rs.stream.color, self.resolution[0], self.resolution[1],
                            rs.format.bgr8, self.fps)
        config.enable_stream(rs.stream.depth, self.resolution[0], self.resolution[1],
                            rs.format.z16, self.fps)

        # Start streaming
        profile = self.pipeline.start(config)

        # Get depth scale for converting depth units to meters
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()

        # Create align object to align depth to color
        self.align = rs.align(rs.stream.color)

        # Auto exposure optimization
        for sensor in profile.get_device().sensors:
            try:
                sensor.set_option(rs.option.enable_auto_exposure, True)
                sensor.set_option(rs.option.enable_auto_white_balance, True)
            except Exception:
                pass

        return self

    def get_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Get aligned color and depth frames"""
        if self.pipeline is None:
            return None, None

        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=1000)
            aligned_frames = self.align.process(frames)

            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()

            if not color_frame:
                return None, None

            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data()) if depth_frame else None

            return color_image, depth_image
        except Exception as e:
            print(f"Frame error: {e}")
            return None, None

    def get_3d_position(self, x: int, y: int, depth_image: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """Get 3D position of a point using depth data"""
        if depth_image is None:
            return None

        try:
            # Get depth at point (in meters)
            depth = depth_image[y, x] * self.depth_scale

            if depth <= 0 or depth > 10:  # Filter invalid depths
                return None

            # Convert to 3D coordinates using camera intrinsics
            intrinsics = self.pipeline.get_active_profile().get_stream(
                rs.stream.color).as_video_stream_profile().get_intrinsics()

            # Simple pinhole camera model
            x_3d = (x - intrinsics.ppx) / intrinsics.fx * depth
            y_3d = (y - intrinsics.ppy) / intrinsics.fy * depth
            z_3d = depth

            return (x_3d, y_3d, z_3d)
        except Exception as e:
            print(f"3D position error: {e}")
            return None

    def stop(self):
        """Stop the pipeline"""
        if self.pipeline:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline = None


class QRDetector:
    """QR code detector with multiple backend support"""

    def __init__(self, backend: str = "auto"):
        """
        Initialize QR detector

        Args:
            backend: "pyzbar", "opencv", or "auto" (tries pyzbar first)
        """
        self.backend = backend
        self.opencv_detector = cv2.QRCodeDetector()

    def detect(self, image: np.ndarray) -> List[QRCode]:
        """Detect QR codes in the image"""
        if self.backend in ["auto", "pyzbar"]:
            codes = self._detect_pyzbar(image)
            if codes:
                return codes

        if self.backend in ["auto", "opencv"]:
            return self._detect_opencv(image)

        return []

    def _detect_pyzbar(self, image: np.ndarray) -> List[QRCode]:
        """Detect QR codes using pyzbar (fast C library)"""
        codes = []

        # Convert to grayscale for better detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply slight sharpening for better detection
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(gray, -1, kernel)

        # Detect barcodes/QR codes
        decoded_objects = pyzbar.decode(sharpened)

        for obj in decoded_objects:
            if obj.type != 'QRCODE':
                continue

            # Get bounding box
            x, y, w, h = obj.rect

            # Get polygon points
            polygon = [(p.x, p.y) for p in obj.polygon]

            # Calculate center
            center_x = x + w // 2
            center_y = y + h // 2

            code = QRCode(
                data=obj.data.decode('utf-8'),
                rect=(x, y, w, h),
                polygon=polygon,
                confidence=1.0,
                timestamp=time.time()
            )
            codes.append(code)

        return codes

    def _detect_opencv(self, image: np.ndarray) -> List[QRCode]:
        """Detect QR codes using OpenCV (fallback)"""
        codes = []

        data, bbox, _ = self.opencv_detector.detectAndDecode(image)

        if data and bbox is not None:
            bbox = bbox[0]
            x = int(min(p[0] for p in bbox))
            y = int(min(p[1] for p in bbox))
            w = int(max(p[0] for p in bbox) - x)
            h = int(max(p[1] for p in bbox) - y)

            polygon = [(int(p[0]), int(p[1])) for p in bbox]

            code = QRCode(
                data=data,
                rect=(x, y, w, h),
                polygon=polygon,
                confidence=1.0,
                timestamp=time.time()
            )
            codes.append(code)

        return codes


class VisionInterpreter:
    """
    AI-based interpreter for QR code content
    Can use local Jetson-optimized models
    """

    def __init__(self, model_type: str = "basic"):
        """
        Initialize vision interpreter

        Args:
            model_type: "basic" (rule-based), "clip" (CLIP model), or custom
        """
        self.model_type = model_type
        self.model = None

        if model_type == "clip":
            self._init_clip_model()

    def _init_clip_model(self):
        """Initialize CLIP model for content understanding"""
        try:
            import torch
            from transformers import CLIPProcessor, CLIPModel

            print("Loading CLIP model...")
            self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

            # Move to GPU if available (Jetson NX)
            if torch.cuda.is_available():
                self.model = self.model.to("cuda")
                print("CLIP model loaded on GPU")
            else:
                print("CLIP model loaded on CPU")
        except ImportError:
            print("CLIP dependencies not installed. Using basic interpreter.")
            self.model_type = "basic"
        except Exception as e:
            print(f"Failed to load CLIP: {e}. Using basic interpreter.")
            self.model_type = "basic"

    def interpret(self, qr_code: QRCode, image: np.ndarray = None) -> dict:
        """
        Interpret QR code content

        Returns:
            Dictionary with interpretation results
        """
        result = {
            "raw_data": qr_code.data,
            "type": self._classify_content(qr_code.data),
            "safe": True,
            "description": "",
            "actions": []
        }

        if self.model_type == "basic":
            result.update(self._basic_interpret(qr_code.data))
        elif self.model_type == "clip" and image is not None:
            result.update(self._clip_interpret(qr_code.data, image))

        return result

    def _classify_content(self, data: str) -> str:
        """Classify the type of QR code content"""
        data_lower = data.lower()

        if data.startswith("http://") or data.startswith("https://"):
            return "url"
        elif data.startswith("WIFI:"):
            return "wifi"
        elif data.startswith("mailto:"):
            return "email"
        elif data.startswith("tel:"):
            return "phone"
        elif data.startswith("geo:"):
            return "location"
        elif data.startswith("BEGIN:VCARD"):
            return "contact"
        elif data.isdigit():
            return "numeric"
        else:
            return "text"

    def _basic_interpret(self, data: str) -> dict:
        """Basic rule-based interpretation"""
        content_type = self._classify_content(data)
        description = ""
        actions = []
        safe = True

        if content_type == "url":
            # Check for suspicious patterns
            suspicious = ["bit.ly", "tinyurl", "goo.gl", "phishing", "login", "verify"]
            if any(s in data.lower() for s in suspicious):
                safe = False
                description = "URL contains shortened link or suspicious pattern"
            else:
                description = f"Web URL: {data}"
                actions.append("open_url")

        elif content_type == "wifi":
            # Parse WiFi credentials
            import re
            ssid_match = re.search(r'S:([^;]+)', data)
            password_match = re.search(r'P:([^;]+)', data)
            ssid = ssid_match.group(1) if ssid_match else "Unknown"
            description = f"WiFi Network: {ssid}"
            actions.append("connect_wifi")

        elif content_type == "location":
            description = f"Geographic location data"
            actions.append("navigate")

        elif content_type == "contact":
            description = "Contact information (vCard)"
            actions.append("save_contact")

        else:
            description = f"Text content ({len(data)} chars)"

        return {
            "description": description,
            "actions": actions,
            "safe": safe
        }

    def _clip_interpret(self, data: str, image: np.ndarray) -> dict:
        """Use CLIP model for advanced interpretation"""
        # This could be extended to analyze the image around the QR code
        # or classify the content semantically
        return self._basic_interpret(data)


class QRScanner:
    """Main QR scanner class combining all components"""

    def __init__(self,
                 use_depth: bool = True,
                 interpreter_type: str = "basic",
                 camera_resolution: Tuple[int, int] = (640, 480)):
        """
        Initialize QR scanner

        Args:
            use_depth: Enable 3D positioning using depth camera
            interpreter_type: "basic" or "clip" for AI interpretation
            camera_resolution: Camera resolution (width, height)
        """
        self.camera = RealSenseCamera(resolution=camera_resolution)
        self.detector = QRDetector(backend="auto")
        self.interpreter = VisionInterpreter(model_type=interpreter_type)
        self.use_depth = use_depth

        self.running = False
        self.callback = None
        self.frame_callback = None

    def start(self):
        """Start the camera"""
        self.camera.start()
        return self

    def stop(self):
        """Stop the camera"""
        self.camera.stop()
        self.running = False

    def set_callback(self, callback):
        """Set callback for detected QR codes"""
        self.callback = callback

    def set_frame_callback(self, callback):
        """Set callback for processed frames"""
        self.frame_callback = callback

    def scan_once(self, timeout: float = 5.0) -> List[Tuple[QRCode, dict]]:
        """
        Scan for QR codes once

        Args:
            timeout: Maximum time to scan in seconds

        Returns:
            List of (QRCode, interpretation) tuples
        """
        start_time = time.time()
        results = []

        while time.time() - start_time < timeout:
            color, depth = self.camera.get_frames()

            if color is None:
                time.sleep(0.01)
                continue

            codes = self.detector.detect(color)

            for code in codes:
                # Add 3D position if depth available
                if self.use_depth and depth is not None:
                    center_x = code.rect[0] + code.rect[2] // 2
                    center_y = code.rect[1] + code.rect[3] // 2
                    code.center_3d = self.camera.get_3d_position(center_x, center_y, depth)

                # Interpret content
                interpretation = self.interpreter.interpret(code, color)

                results.append((code, interpretation))

            if results:
                break

            time.sleep(0.01)

        return results

    def scan_continuous(self, callback=None, display: bool = True):
        """
        Continuously scan for QR codes

        Args:
            callback: Function to call with (QRCode, interpretation) when detected
            display: Show live preview window
        """
        self.running = True

        if callback:
            self.callback = callback

        print("Starting continuous QR scanning... (Press 'q' to quit)")

        while self.running:
            color, depth = self.camera.get_frames()

            if color is None:
                continue

            codes = self.detector.detect(color)

            for code in codes:
                # Add 3D position
                if self.use_depth and depth is not None:
                    center_x = code.rect[0] + code.rect[2] // 2
                    center_y = code.rect[1] + code.rect[3] // 2
                    code.center_3d = self.camera.get_3d_position(center_x, center_y, depth)

                # Interpret content
                interpretation = self.interpreter.interpret(code, color)

                # Draw on image
                self._draw_qr_code(color, code, interpretation)

                # Call callback
                if self.callback:
                    self.callback(code, interpretation)

                # Print result
                print(f"\n{'='*50}")
                print(f"QR Code Detected: {code.data[:50]}...")
                print(f"Type: {interpretation['type']}")
                print(f"Description: {interpretation['description']}")
                if code.center_3d:
                    print(f"3D Position: X={code.center_3d[0]:.2f}m, Y={code.center_3d[1]:.2f}m, Z={code.center_3d[2]:.2f}m")

            # Call frame callback
            if self.frame_callback:
                self.frame_callback(color, codes)

            # Display
            if display:
                cv2.imshow("QR Scanner", color)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.running = False

    def _draw_qr_code(self, image: np.ndarray, code: QRCode, interpretation: dict):
        """Draw QR code annotation on image"""
        # Draw polygon
        pts = np.array(code.polygon, np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.polylines(image, [pts], True, (0, 255, 0), 2)

        # Draw bounding box
        x, y, w, h = code.rect
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Draw center point
        center_x = x + w // 2
        center_y = y + h // 2
        cv2.circle(image, (center_x, center_y), 5, (0, 0, 255), -1)

        # Draw text
        text = f"{interpretation['type']}: {code.data[:30]}"
        cv2.putText(image, text, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Draw 3D position if available
        if code.center_3d:
            pos_text = f"({code.center_3d[2]:.2f}m)"
            cv2.putText(image, pos_text, (x, y + h + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description="QR Code Scanner with RealSense Camera")
    parser.add_argument("--no-depth", action="store_true", help="Disable depth sensing")
    parser.add_argument("--interpreter", choices=["basic", "clip"], default="basic",
                       help="Interpreter type (basic or clip)")
    parser.add_argument("--single", action="store_true", help="Single scan mode")
    parser.add_argument("--resolution", type=int, nargs=2, default=[640, 480],
                       help="Camera resolution (width height)")
    parser.add_argument("--no-display", action="store_true", help="Disable display window")

    args = parser.parse_args()

    # Create scanner
    scanner = QRScanner(
        use_depth=not args.no_depth,
        interpreter_type=args.interpreter,
        camera_resolution=tuple(args.resolution)
    )

    try:
        scanner.start()

        if args.single:
            # Single scan mode
            print("Scanning for QR codes...")
            results = scanner.scan_once(timeout=10.0)

            if results:
                print(f"\nFound {len(results)} QR code(s):")
                for code, interp in results:
                    print(f"\n  Data: {code.data}")
                    print(f"  Type: {interp['type']}")
                    print(f"  Description: {interp['description']}")
                    if code.center_3d:
                        print(f"  3D Position: {code.center_3d}")
            else:
                print("No QR codes found")
        else:
            # Continuous scanning
            scanner.scan_continuous(display=not args.no_display)

    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        scanner.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
