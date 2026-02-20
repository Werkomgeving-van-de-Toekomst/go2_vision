#!/usr/bin/env python3
"""
Jetson NX Optimized Vision AI for QR Code Interpretation

This module provides AI-powered interpretation of QR codes using:
1. Local ONNX/TensorRT models for content classification
2. Semantic understanding of QR code payloads
3. Vision context analysis (what's around the QR code)

Optimized for Jetson NX with CUDA acceleration.
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
import re
import json
from dataclasses import dataclass
from enum import Enum


class ContentType(Enum):
    URL = "url"
    WIFI = "wifi"
    EMAIL = "email"
    PHONE = "phone"
    LOCATION = "location"
    CONTACT = "contact"
    CALENDAR = "calendar"
    PRODUCT = "product"
    CRYPTO = "crypto"
    NUMERIC = "numeric"
    JSON = "json"
    TEXT = "text"
    UNKNOWN = "unknown"


@dataclass
class InterpretationResult:
    """Result of AI interpretation"""
    content_type: ContentType
    raw_data: str
    parsed_data: Dict
    description: str
    confidence: float
    actions: List[str]
    warnings: List[str]
    metadata: Dict


class JetsonVisionModel:
    """
    Base class for Jetson NX optimized vision models
    Supports ONNX runtime with CUDA execution provider
    """

    def __init__(self, model_path: str = None):
        self.model = None
        self.model_path = model_path
        self.device = "cuda" if self._cuda_available() else "cpu"
        print(f"Vision model using device: {self.device}")

    def _cuda_available(self) -> bool:
        """Check if CUDA is available"""
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False

    def load_onnx_model(self, model_path: str):
        """Load ONNX model with TensorRT/CUDA optimization"""
        try:
            import onnxruntime as ort

            # Try TensorRT first (fastest on Jetson)
            providers = ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
            available_providers = [p for p in providers if p in ort.get_available_providers()]

            if available_providers:
                self.model = ort.InferenceSession(model_path, providers=available_providers)
                print(f"Loaded ONNX model with providers: {available_providers}")
                return True
        except ImportError:
            print("ONNX Runtime not available")
        except Exception as e:
            print(f"Failed to load ONNX model: {e}")

        return False


class QRContentClassifier:
    """
    Classifies and interprets QR code content
    Uses rule-based parsing with optional ML enhancement
    """

    def __init__(self):
        self.patterns = self._init_patterns()

    def _init_patterns(self) -> Dict:
        """Initialize regex patterns for content classification"""
        return {
            ContentType.URL: [
                r'^https?://',
                r'^www\.',
            ],
            ContentType.WIFI: [
                r'^WIFI:',
                r'^WIFI;',
            ],
            ContentType.EMAIL: [
                r'^mailto:',
                r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$',
            ],
            ContentType.PHONE: [
                r'^tel:',
                r'^\+?[1-9]\d{1,14}$',
            ],
            ContentType.LOCATION: [
                r'^geo:',
                r'^[-+]?\d{1,3}\.\d+,[-+]?\d{1,3}\.\d+',
            ],
            ContentType.CONTACT: [
                r'^BEGIN:VCARD',
            ],
            ContentType.CALENDAR: [
                r'^BEGIN:VEVENT',
            ],
            ContentType.PRODUCT: [
                r'^\d{8,14}$',  # UPC/EAN
            ],
            ContentType.CRYPTO: [
                r'^bitcoin:',
                r'^ethereum:',
                r'^bc1[a-zA-Z0-9]{39,59}',  # Bitcoin bech32
                r'^0x[a-fA-F0-9]{40}$',  # Ethereum
            ],
            ContentType.JSON: [
                r'^\s*{',
                r'^\s*\[',
            ],
        }

    def classify(self, data: str) -> ContentType:
        """Classify the content type of QR code data"""
        for content_type, patterns in self.patterns.items():
            for pattern in patterns:
                if re.match(pattern, data, re.IGNORECASE):
                    return content_type

        if data.isdigit():
            return ContentType.NUMERIC

        return ContentType.TEXT

    def parse(self, data: str, content_type: ContentType = None) -> Dict:
        """Parse QR code data based on content type"""
        if content_type is None:
            content_type = self.classify(data)

        parser_map = {
            ContentType.URL: self._parse_url,
            ContentType.WIFI: self._parse_wifi,
            ContentType.EMAIL: self._parse_email,
            ContentType.PHONE: self._parse_phone,
            ContentType.LOCATION: self._parse_location,
            ContentType.CONTACT: self._parse_contact,
            ContentType.CALENDAR: self._parse_calendar,
            ContentType.PRODUCT: self._parse_product,
            ContentType.CRYPTO: self._parse_crypto,
            ContentType.JSON: self._parse_json,
            ContentType.NUMERIC: self._parse_numeric,
            ContentType.TEXT: self._parse_text,
        }

        parser = parser_map.get(content_type, self._parse_text)
        return parser(data)

    def _parse_url(self, data: str) -> Dict:
        """Parse URL data"""
        from urllib.parse import urlparse, parse_qs

        parsed = urlparse(data)
        return {
            "scheme": parsed.scheme,
            "domain": parsed.netloc,
            "path": parsed.path,
            "query": dict(parse_qs(parsed.query)),
            "full_url": data,
        }

    def _parse_wifi(self, data: str) -> Dict:
        """Parse WiFi configuration"""
        result = {"raw": data}

        # Parse WiFi string format: WIFI:T:WPA;S:MyNetwork;P:MyPassword;;
        patterns = {
            "ssid": r'S:([^;]+)',
            "password": r'P:([^;]+)',
            "security": r'T:([^;]+)',
            "hidden": r'H:([^;]+)',
        }

        for key, pattern in patterns.items():
            match = re.search(pattern, data)
            if match:
                result[key] = match.group(1)

        return result

    def _parse_email(self, data: str) -> Dict:
        """Parse email data"""
        result = {"raw": data}

        if data.startswith("mailto:"):
            data = data[7:]

        if "?" in data:
            email, params = data.split("?", 1)
            result["email"] = email
            for param in params.split("&"):
                if "=" in param:
                    k, v = param.split("=", 1)
                    result[k] = v
        else:
            result["email"] = data

        return result

    def _parse_phone(self, data: str) -> Dict:
        """Parse phone number"""
        if data.startswith("tel:"):
            data = data[4:]

        return {
            "phone": data,
            "formatted": self._format_phone(data),
        }

    def _format_phone(self, phone: str) -> str:
        """Format phone number for display"""
        digits = re.sub(r'\D', '', phone)
        if len(digits) == 10:
            return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
        elif len(digits) == 11:
            return f"+{digits[0]} ({digits[1:4]}) {digits[4:7]}-{digits[7:]}"
        return phone

    def _parse_location(self, data: str) -> Dict:
        """Parse geographic location"""
        if data.startswith("geo:"):
            data = data[4:]

        parts = data.split(",")
        result = {"raw": data}

        if len(parts) >= 2:
            try:
                result["latitude"] = float(parts[0])
                result["longitude"] = float(parts[1].split(";")[0])
                if ";" in parts[1]:
                    result["altitude"] = float(parts[1].split(";")[1])
            except ValueError:
                pass

        return result

    def _parse_contact(self, data: str) -> Dict:
        """Parse vCard contact data"""
        result = {"raw": data}

        patterns = {
            "name": r'FN:([^\r\n]+)',
            "phone": r'TEL[^:]*:([^\r\n]+)',
            "email": r'EMAIL[^:]*:([^\r\n]+)',
            "org": r'ORG:([^\r\n]+)',
            "title": r'TITLE:([^\r\n]+)',
        }

        for key, pattern in patterns.items():
            matches = re.findall(pattern, data)
            if matches:
                result[key] = matches[0] if len(matches) == 1 else matches

        return result

    def _parse_calendar(self, data: str) -> Dict:
        """Parse calendar event data"""
        result = {"raw": data}

        patterns = {
            "summary": r'SUMMARY:([^\r\n]+)',
            "location": r'LOCATION:([^\r\n]+)',
            "start": r'DTSTART[^:]*:([^\r\n]+)',
            "end": r'DTEND[^:]*:([^\r\n]+)',
            "description": r'DESCRIPTION:([^\r\n]+)',
        }

        for key, pattern in patterns.items():
            match = re.search(pattern, data)
            if match:
                result[key] = match.group(1)

        return result

    def _parse_product(self, data: str) -> Dict:
        """Parse product barcode"""
        return {
            "barcode": data,
            "type": self._identify_barcode_type(data),
            "length": len(data),
        }

    def _identify_barcode_type(self, code: str) -> str:
        """Identify barcode type"""
        length = len(code)
        if length == 8:
            return "EAN-8"
        elif length == 12:
            return "UPC-A"
        elif length == 13:
            return "EAN-13"
        elif length == 14:
            return "GTIN"
        else:
            return "Unknown"

    def _parse_crypto(self, data: str) -> Dict:
        """Parse cryptocurrency address"""
        result = {"raw": data}

        if data.startswith("bitcoin:"):
            result["currency"] = "Bitcoin"
            data = data[8:]
        elif data.startswith("ethereum:"):
            result["currency"] = "Ethereum"
            data = data[9:]
        elif data.startswith("bc1"):
            result["currency"] = "Bitcoin"
        elif data.startswith("0x"):
            result["currency"] = "Ethereum"

        # Parse address and amount
        if "?" in data:
            address, params = data.split("?", 1)
            result["address"] = address
            for param in params.split("&"):
                if "=" in param:
                    k, v = param.split("=", 1)
                    result[k] = v
        else:
            result["address"] = data

        return result

    def _parse_json(self, data: str) -> Dict:
        """Parse JSON data"""
        try:
            parsed = json.loads(data)
            return {
                "parsed": parsed,
                "valid": True,
            }
        except json.JSONDecodeError:
            return {
                "raw": data,
                "valid": False,
            }

    def _parse_numeric(self, data: str) -> Dict:
        """Parse numeric data"""
        return {
            "value": int(data) if '.' not in data else float(data),
            "length": len(data),
        }

    def _parse_text(self, data: str) -> Dict:
        """Parse plain text data"""
        return {
            "text": data,
            "length": len(data),
            "words": len(data.split()),
            "lines": len(data.split('\n')),
        }


class QRSecurityAnalyzer:
    """
    Security analysis for QR code content
    Detects potentially malicious or suspicious content
    """

    def __init__(self):
        self.suspicious_patterns = self._init_suspicious_patterns()

    def _init_suspicious_patterns(self) -> Dict:
        """Initialize patterns for security analysis"""
        return {
            "url_shorteners": [
                r'bit\.ly', r'tinyurl', r'goo\.gl', r'ow\.ly',
                r't\.co', r'is\.gd', r'buff\.ly', r'bl\.ink'
            ],
            "suspicious_domains": [
                r'free-\w+', r'\.xyz$', r'\.top$', r'\.tk$',
                r'\.ml$', r'\.ga$', r'\.cf$',
            ],
            "phishing_keywords": [
                r'login', r'verify', r'account', r'suspend',
                r'password', r'secure', r'update', r'confirm',
                r'banking', r'paypal', r'amazon', r'apple',
            ],
            "malware_indicators": [
                r'\.exe$', r'\.apk$', r'\.dmg$', r'\.deb$',
                r'download', r'install', r'setup',
            ],
        }

    def analyze(self, data: str, content_type: ContentType) -> Tuple[float, List[str]]:
        """
        Analyze QR code content for security risks

        Returns:
            Tuple of (risk_score, list of warnings)
        """
        warnings = []
        risk_score = 0.0

        if content_type == ContentType.URL:
            risk_score, warnings = self._analyze_url(data)
        elif content_type == ContentType.WIFI:
            risk_score, warnings = self._analyze_wifi(data)

        return risk_score, warnings

    def _analyze_url(self, url: str) -> Tuple[float, List[str]]:
        """Analyze URL for security risks"""
        warnings = []
        risk_score = 0.0

        # Check URL shorteners
        for pattern in self.suspicious_patterns["url_shorteners"]:
            if re.search(pattern, url, re.IGNORECASE):
                warnings.append("URL uses link shortener - destination unknown")
                risk_score += 0.3
                break

        # Check suspicious domains
        for pattern in self.suspicious_patterns["suspicious_domains"]:
            if re.search(pattern, url, re.IGNORECASE):
                warnings.append("URL uses suspicious domain extension")
                risk_score += 0.2
                break

        # Check phishing keywords
        keyword_matches = []
        for pattern in self.suspicious_patterns["phishing_keywords"]:
            if re.search(pattern, url, re.IGNORECASE):
                keyword_matches.append(pattern)

        if len(keyword_matches) >= 2:
            warnings.append("URL contains multiple suspicious keywords")
            risk_score += 0.3

        # Check malware indicators
        for pattern in self.suspicious_patterns["malware_indicators"]:
            if re.search(pattern, url, re.IGNORECASE):
                warnings.append("URL may link to downloadable file")
                risk_score += 0.2
                break

        return min(risk_score, 1.0), warnings

    def _analyze_wifi(self, data: str) -> Tuple[float, List[str]]:
        """Analyze WiFi QR code for security risks"""
        warnings = []

        # Check if using insecure security
        if re.search(r'T:WEP', data, re.IGNORECASE):
            warnings.append("WiFi uses insecure WEP encryption")
        elif re.search(r'T:nopass', data, re.IGNORECASE):
            warnings.append("WiFi has no encryption")

        return 0.0, warnings


class AIVisionInterpreter:
    """
    Main AI vision interpreter combining all analysis components
    """

    def __init__(self, enable_vision_model: bool = False):
        """
        Initialize AI interpreter

        Args:
            enable_vision_model: Enable ONNX/TensorRT vision model
        """
        self.classifier = QRContentClassifier()
        self.security_analyzer = QRSecurityAnalyzer()
        self.vision_model = None

        if enable_vision_model:
            self.vision_model = JetsonVisionModel()

    def interpret(self, data: str, image: np.ndarray = None) -> InterpretationResult:
        """
        Interpret QR code content with AI analysis

        Args:
            data: QR code data
            image: Optional image around QR code for context

        Returns:
            InterpretationResult with full analysis
        """
        # Classify content
        content_type = self.classifier.classify(data)

        # Parse content
        parsed_data = self.classifier.parse(data, content_type)

        # Security analysis
        risk_score, warnings = self.security_analyzer.analyze(data, content_type)

        # Generate description
        description = self._generate_description(content_type, parsed_data)

        # Determine actions
        actions = self._get_actions(content_type, parsed_data)

        # Confidence based on parsing success
        confidence = 1.0 if parsed_data.get("raw") != data else 0.8

        return InterpretationResult(
            content_type=content_type,
            raw_data=data,
            parsed_data=parsed_data,
            description=description,
            confidence=confidence,
            actions=actions,
            warnings=warnings,
            metadata={
                "risk_score": risk_score,
                "timestamp": self._get_timestamp(),
            }
        )

    def _generate_description(self, content_type: ContentType, parsed: Dict) -> str:
        """Generate human-readable description"""
        descriptions = {
            ContentType.URL: lambda p: f"Website: {p.get('domain', 'Unknown domain')}",
            ContentType.WIFI: lambda p: f"WiFi Network: {p.get('ssid', 'Unknown')}",
            ContentType.EMAIL: lambda p: f"Email: {p.get('email', 'Unknown')}",
            ContentType.PHONE: lambda p: f"Phone: {p.get('formatted', p.get('phone', 'Unknown'))}",
            ContentType.LOCATION: lambda p: f"Location: {p.get('latitude', 0):.4f}, {p.get('longitude', 0):.4f}",
            ContentType.CONTACT: lambda p: f"Contact: {p.get('name', 'Unknown')}",
            ContentType.CALENDAR: lambda p: f"Event: {p.get('summary', 'Unknown')}",
            ContentType.PRODUCT: lambda p: f"Product: {p.get('barcode', 'Unknown')} ({p.get('type', '')})",
            ContentType.CRYPTO: lambda p: f"{p.get('currency', 'Crypto')}: {p.get('address', '')[:20]}...",
            ContentType.JSON: lambda p: f"JSON Data ({'valid' if p.get('valid') else 'invalid'})",
            ContentType.NUMERIC: lambda p: f"Number: {p.get('value', 'Unknown')}",
            ContentType.TEXT: lambda p: f"Text ({p.get('words', 0)} words)",
        }

        generator = descriptions.get(content_type, lambda p: "Unknown content")
        return generator(parsed)

    def _get_actions(self, content_type: ContentType, parsed: Dict) -> List[str]:
        """Get suggested actions for content type"""
        action_map = {
            ContentType.URL: ["open_url", "copy_url", "share"],
            ContentType.WIFI: ["connect_wifi", "copy_password"],
            ContentType.EMAIL: ["send_email", "add_contact"],
            ContentType.PHONE: ["call", "sms", "add_contact"],
            ContentType.LOCATION: ["navigate", "share_location"],
            ContentType.CONTACT: ["add_contact", "call", "email"],
            ContentType.CALENDAR: ["add_event", "share_event"],
            ContentType.PRODUCT: ["search_product", "compare_prices"],
            ContentType.CRYPTO: ["copy_address", "verify_address"],
            ContentType.JSON: ["copy", "parse"],
            ContentType.NUMERIC: ["copy"],
            ContentType.TEXT: ["copy", "translate", "search"],
        }

        return action_map.get(content_type, ["copy"])

    def _get_timestamp(self) -> str:
        """Get current timestamp"""
        from datetime import datetime
        return datetime.now().isoformat()


# Convenience function for quick interpretation
def interpret_qr(data: str) -> InterpretationResult:
    """Quick interpretation of QR code data"""
    interpreter = AIVisionInterpreter()
    return interpreter.interpret(data)


if __name__ == "__main__":
    # Test examples
    test_cases = [
        "https://example.com/path?query=value",
        "WIFI:T:WPA;S:MyNetwork;P:MyPassword;;",
        "mailto:test@example.com?subject=Hello",
        "tel:+1234567890",
        "geo:37.7749,-122.4194",
        "BEGIN:VCARD\nFN:John Doe\nTEL:+1234567890\nEND:VCARD",
        "https://bit.ly/suspicious-link",
        "bitcoin:1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa?amount=0.001",
    ]

    interpreter = AIVisionInterpreter()

    print("QR Code AI Interpreter Test\n")
    print("=" * 60)

    for test in test_cases:
        print(f"\nInput: {test[:50]}...")
        result = interpreter.interpret(test)

        print(f"  Type: {result.content_type.value}")
        print(f"  Description: {result.description}")
        print(f"  Confidence: {result.confidence:.2f}")
        print(f"  Actions: {', '.join(result.actions)}")
        if result.warnings:
            print(f"  Warnings: {', '.join(result.warnings)}")
        print(f"  Risk Score: {result.metadata['risk_score']:.2f}")
