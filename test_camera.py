"""RTSP 카메라 연결 테스트"""
import cv2
import os

# RTSP URL
url = "rtsp://192.168.50.172:554/stream0?username=admin&password=123456"

print(f"Testing connection to: {url}")
print("-" * 50)

# 방법 1: 기본 연결
print("\n[Test 1] Default connection...")
cap = cv2.VideoCapture(url)
if cap.isOpened():
    ret, frame = cap.read()
    if ret:
        print(f"  ✓ Success! Frame size: {frame.shape}")
    else:
        print("  ✗ Connected but can't read frame")
    cap.release()
else:
    print("  ✗ Failed to open")

# 방법 2: FFMPEG 백엔드
print("\n[Test 2] FFMPEG backend...")
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
if cap.isOpened():
    ret, frame = cap.read()
    if ret:
        print(f"  ✓ Success! Frame size: {frame.shape}")
    else:
        print("  ✗ Connected but can't read frame")
    cap.release()
else:
    print("  ✗ Failed to open")

# 방법 3: TCP 강제 사용
print("\n[Test 3] FFMPEG with TCP transport...")
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
if cap.isOpened():
    ret, frame = cap.read()
    if ret:
        print(f"  ✓ Success! Frame size: {frame.shape}")
    else:
        print("  ✗ Connected but can't read frame")
    cap.release()
else:
    print("  ✗ Failed to open")

# 방법 4: 다른 스트림 경로 시도
print("\n[Test 4] Trying stream1 (sub-stream)...")
url2 = "rtsp://192.168.50.172:554/stream1?username=admin&password=123456"
cap = cv2.VideoCapture(url2, cv2.CAP_FFMPEG)
if cap.isOpened():
    ret, frame = cap.read()
    if ret:
        print(f"  ✓ Success! Frame size: {frame.shape}")
    else:
        print("  ✗ Connected but can't read frame")
    cap.release()
else:
    print("  ✗ Failed to open")

# 방법 5: 인증 URL 형식 변경
print("\n[Test 5] Different auth format...")
url3 = "rtsp://admin:123456@192.168.50.172:554/stream0"
cap = cv2.VideoCapture(url3, cv2.CAP_FFMPEG)
if cap.isOpened():
    ret, frame = cap.read()
    if ret:
        print(f"  ✓ Success! Frame size: {frame.shape}")
    else:
        print("  ✗ Connected but can't read frame")
    cap.release()
else:
    print("  ✗ Failed to open")

print("\n" + "-" * 50)
print("Test complete!")
