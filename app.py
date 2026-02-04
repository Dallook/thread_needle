from flask import Flask, render_template, request, jsonify
import os
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# 모델 로드
model = YOLO('best.pt')

# 업로드 폴더 설정
UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/camera')
def camera():
    return render_template('camera.html')

@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({'error': '이미지가 없습니다'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': '파일이 선택되지 않았습니다'}), 400

    # 이미지 저장
    filename = file.filename
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    # YOLO 추론
    results = model(filepath, conf=0.5)

    # 결과 이미지 저장
    result_filename = f'result_{filename}'
    result_filepath = os.path.join(RESULT_FOLDER, result_filename)

    # 원본 이미지 로드
    img = cv2.imread(filepath)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    overlay = img.copy()

    # 불량 영역 강조 표시
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        conf = float(box.conf[0])

        # 반투명 빨간색 영역 채우기
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), -1)

        # 두꺼운 빨간색 테두리
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 4)

        # 모서리 강조 (코너 마커)
        corner_len = min(30, (x2-x1)//4, (y2-y1)//4)
        # 좌상단
        cv2.line(img, (x1, y1), (x1 + corner_len, y1), (255, 255, 0), 6)
        cv2.line(img, (x1, y1), (x1, y1 + corner_len), (255, 255, 0), 6)
        # 우상단
        cv2.line(img, (x2, y1), (x2 - corner_len, y1), (255, 255, 0), 6)
        cv2.line(img, (x2, y1), (x2, y1 + corner_len), (255, 255, 0), 6)
        # 좌하단
        cv2.line(img, (x1, y2), (x1 + corner_len, y2), (255, 255, 0), 6)
        cv2.line(img, (x1, y2), (x1, y2 - corner_len), (255, 255, 0), 6)
        # 우하단
        cv2.line(img, (x2, y2), (x2 - corner_len, y2), (255, 255, 0), 6)
        cv2.line(img, (x2, y2), (x2, y2 - corner_len), (255, 255, 0), 6)

        # 라벨 배경
        label = f"{cls_name} {conf*100:.1f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(img, (x1, y1 - th - 15), (x1 + tw + 10, y1), (255, 0, 0), -1)
        cv2.putText(img, label, (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # 반투명 오버레이 합성 (30% 투명도)
    result_img = cv2.addWeighted(overlay, 0.3, img, 0.7, 0)
    Image.fromarray(result_img).save(result_filepath)

    # 검출 결과 정보
    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        conf = float(box.conf[0])
        detections.append({
            'class': cls_name,
            'confidence': round(conf * 100, 2)
        })

    # 불량 여부 판단
    is_defective = len(detections) > 0

    return jsonify({
        'success': True,
        'result_image': f'/static/results/{result_filename}',
        'original_image': f'/static/uploads/{filename}',
        'detections': detections,
        'is_defective': is_defective,
        'defect_count': len(detections)
    })

@app.route('/detect_frame', methods=['POST'])
def detect_frame():
    """실시간 카메라 프레임 검출"""
    if 'image' not in request.files:
        return jsonify({'error': '이미지가 없습니다'}), 400

    file = request.files['image']

    # 메모리에서 직접 처리 (파일 저장 없이)
    import io
    img_bytes = file.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({'error': '이미지를 읽을 수 없습니다'}), 400

    # YOLO 추론
    results = model(img, conf=0.5, verbose=False)

    # 검출 결과
    detections = []
    boxes = []

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        conf = float(box.conf[0])

        detections.append({
            'class': cls_name,
            'confidence': round(conf * 100, 2)
        })

        boxes.append({
            'coords': [x1, y1, x2, y2],
            'class': cls_name,
            'confidence': round(conf * 100, 2)
        })

    is_defective = len(detections) > 0

    return jsonify({
        'success': True,
        'detections': detections,
        'boxes': boxes,
        'is_defective': is_defective,
        'defect_count': len(detections)
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
