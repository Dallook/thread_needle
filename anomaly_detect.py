"""
비지도 학습 기반 원단 결함 탐지 (Anomaly Detection)
PatchCore 알고리즘 사용
"""

import os
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings('ignore')

class FabricAnomalyDetector:
    def __init__(self, patch_size=64, stride=32):
        self.patch_size = patch_size
        self.stride = stride
        self.normal_features = []
        self.nn_model = None
        self.threshold = None

        # 이미지 전처리
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

        # 사전학습된 ResNet 특징 추출기
        from torchvision.models import resnet18, ResNet18_Weights
        self.feature_extractor = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.feature_extractor = torch.nn.Sequential(*list(self.feature_extractor.children())[:-2])
        self.feature_extractor.eval()

        if torch.cuda.is_available():
            self.feature_extractor = self.feature_extractor.cuda()

    def extract_patches(self, image):
        """이미지에서 패치 추출"""
        h, w = image.shape[:2]
        patches = []
        positions = []

        for y in range(0, h - self.patch_size + 1, self.stride):
            for x in range(0, w - self.patch_size + 1, self.stride):
                patch = image[y:y+self.patch_size, x:x+self.patch_size]
                patches.append(patch)
                positions.append((x, y))

        return patches, positions

    def extract_features(self, patches):
        """패치들의 특징 추출"""
        features = []

        with torch.no_grad():
            for patch in patches:
                img = Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
                img = img.resize((224, 224))
                tensor = self.transform(img).unsqueeze(0)

                if torch.cuda.is_available():
                    tensor = tensor.cuda()

                feat = self.feature_extractor(tensor)
                feat = torch.nn.functional.adaptive_avg_pool2d(feat, 1)
                feat = feat.flatten().cpu().numpy()
                features.append(feat)

        return np.array(features)

    def train(self, image_folder, augment=True):
        """정상 이미지로 학습"""
        print("정상 이미지 학습 중...")

        all_features = []

        for filename in os.listdir(image_folder):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                filepath = os.path.join(image_folder, filename)
                image = cv2.imread(filepath)

                if image is None:
                    continue

                # 원본 이미지에서 특징 추출
                images_to_process = [image]

                # 데이터 증강
                if augment:
                    # 회전
                    for angle in [90, 180, 270]:
                        rotated = self._rotate_image(image, angle)
                        images_to_process.append(rotated)

                    # 좌우 반전
                    flipped = cv2.flip(image, 1)
                    images_to_process.append(flipped)

                    # 밝기 조절
                    bright = cv2.convertScaleAbs(image, alpha=1.2, beta=20)
                    dark = cv2.convertScaleAbs(image, alpha=0.8, beta=-20)
                    images_to_process.extend([bright, dark])

                for img in images_to_process:
                    patches, _ = self.extract_patches(img)
                    if patches:
                        features = self.extract_features(patches)
                        all_features.append(features)

        if not all_features:
            raise ValueError("학습할 이미지가 없습니다!")

        self.normal_features = np.vstack(all_features)
        print(f"총 {len(self.normal_features)}개의 정상 패치 특징 학습됨")

        # K-NN 모델 학습
        self.nn_model = NearestNeighbors(n_neighbors=5, metric='euclidean')
        self.nn_model.fit(self.normal_features)

        # 임계값 설정 (정상 데이터의 거리 분포 기반)
        distances, _ = self.nn_model.kneighbors(self.normal_features)
        mean_distances = distances.mean(axis=1)
        self.threshold = np.percentile(mean_distances, 95)
        print(f"이상 탐지 임계값: {self.threshold:.4f}")

        return self

    def _rotate_image(self, image, angle):
        """이미지 회전"""
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, matrix, (w, h))
        return rotated

    def detect(self, image_path, sensitivity=1.0):
        """이미지에서 결함 탐지"""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"이미지를 불러올 수 없습니다: {image_path}")

        patches, positions = self.extract_patches(image)

        if not patches:
            return image, [], 0.0

        features = self.extract_features(patches)

        # K-NN으로 이상 점수 계산
        distances, _ = self.nn_model.kneighbors(features)
        anomaly_scores = distances.mean(axis=1)

        # 결함 영역 찾기
        adjusted_threshold = self.threshold * sensitivity
        anomaly_mask = anomaly_scores > adjusted_threshold

        # 결과 시각화
        result_image = image.copy()
        heatmap = np.zeros(image.shape[:2], dtype=np.float32)
        count_map = np.zeros(image.shape[:2], dtype=np.float32)

        defect_regions = []

        for i, (pos, score, is_anomaly) in enumerate(zip(positions, anomaly_scores, anomaly_mask)):
            x, y = pos

            # 히트맵 업데이트
            heatmap[y:y+self.patch_size, x:x+self.patch_size] += score
            count_map[y:y+self.patch_size, x:x+self.patch_size] += 1

            if is_anomaly:
                defect_regions.append({
                    'x': x,
                    'y': y,
                    'width': self.patch_size,
                    'height': self.patch_size,
                    'score': float(score)
                })

        # 히트맵 정규화
        count_map[count_map == 0] = 1
        heatmap = heatmap / count_map

        # 히트맵 시각화
        heatmap_normalized = ((heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8) * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_normalized, cv2.COLORMAP_JET)

        # 결함 영역 병합 및 표시
        if defect_regions:
            # 결함 영역 병합
            merged_regions = self._merge_regions(defect_regions)

            for region in merged_regions:
                x, y, w, h = region['x'], region['y'], region['width'], region['height']
                cv2.rectangle(result_image, (x, y), (x+w, y+h), (0, 0, 255), 3)
                label = f"Defect {region['score']:.2f}"
                cv2.putText(result_image, label, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # 결과 이미지 = 원본 + 히트맵 오버레이
        overlay = cv2.addWeighted(result_image, 0.7, heatmap_colored, 0.3, 0)

        # 전체 이상 점수
        max_anomaly_score = float(anomaly_scores.max()) if len(anomaly_scores) > 0 else 0.0

        return overlay, defect_regions, max_anomaly_score

    def _merge_regions(self, regions, overlap_thresh=0.3):
        """겹치는 결함 영역 병합"""
        if not regions:
            return []

        boxes = []
        scores = []
        for r in regions:
            boxes.append([r['x'], r['y'], r['x']+r['width'], r['y']+r['height']])
            scores.append(r['score'])

        boxes = np.array(boxes)
        scores = np.array(scores)

        # NMS 적용
        indices = self._nms(boxes, scores, overlap_thresh)

        merged = []
        for i in indices:
            merged.append({
                'x': int(boxes[i][0]),
                'y': int(boxes[i][1]),
                'width': int(boxes[i][2] - boxes[i][0]),
                'height': int(boxes[i][3] - boxes[i][1]),
                'score': float(scores[i])
            })

        return merged

    def _nms(self, boxes, scores, thresh):
        """Non-Maximum Suppression"""
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h

            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= thresh)[0]
            order = order[inds + 1]

        return keep

    def save(self, path):
        """모델 저장"""
        import pickle
        data = {
            'normal_features': self.normal_features,
            'threshold': self.threshold,
            'patch_size': self.patch_size,
            'stride': self.stride
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"모델 저장됨: {path}")

    def load(self, path):
        """모델 로드"""
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)

        self.normal_features = data['normal_features']
        self.threshold = data['threshold']
        self.patch_size = data['patch_size']
        self.stride = data['stride']

        self.nn_model = NearestNeighbors(n_neighbors=5, metric='euclidean')
        self.nn_model.fit(self.normal_features)
        print(f"모델 로드됨: {path}")
        return self


if __name__ == "__main__":
    # 학습
    detector = FabricAnomalyDetector(patch_size=64, stride=32)
    detector.train("anomaly_dataset/train/good", augment=True)
    detector.save("anomaly_model.pkl")

    # 테스트
    print("\n결함 이미지 테스트:")
    result_img, defects, score = detector.detect(
        "anomaly_dataset/test/defect/defect_01.png",
        sensitivity=0.8
    )

    print(f"최대 이상 점수: {score:.4f}")
    print(f"탐지된 결함 영역: {len(defects)}개")

    # 결과 저장
    cv2.imwrite("anomaly_result.jpg", result_img)
    print("결과 이미지 저장됨: anomaly_result.jpg")
