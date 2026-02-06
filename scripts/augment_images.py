"""
이미지 증강(Augmentation) 스크립트

라벨 없는 이미지를 다양하게 변형하여 데이터를 늘립니다.
8장 → 80장 이상으로 증강 가능

사용법:
    python scripts/augment_images.py --input data/unlabeled --output data/unlabeled_aug --multiply 10
"""

import argparse
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


class ImageAugmentor:
    """이미지 증강 클래스"""

    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)

    def horizontal_flip(self, img: np.ndarray) -> np.ndarray:
        """좌우 반전"""
        return cv2.flip(img, 1)

    def vertical_flip(self, img: np.ndarray) -> np.ndarray:
        """상하 반전"""
        return cv2.flip(img, 0)

    def rotate(self, img: np.ndarray, angle: float) -> np.ndarray:
        """회전 (배경은 검정)"""
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

    def adjust_brightness(self, img: np.ndarray, factor: float) -> np.ndarray:
        """밝기 조정 (0.5~1.5)"""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    def adjust_contrast(self, img: np.ndarray, factor: float) -> np.ndarray:
        """대비 조정 (0.5~1.5)"""
        mean = np.mean(img)
        return np.clip((img - mean) * factor + mean, 0, 255).astype(np.uint8)

    def add_noise(self, img: np.ndarray, intensity: float = 0.02) -> np.ndarray:
        """가우시안 노이즈 추가"""
        noise = np.random.randn(*img.shape) * 255 * intensity
        return np.clip(img + noise, 0, 255).astype(np.uint8)

    def blur(self, img: np.ndarray, ksize: int = 3) -> np.ndarray:
        """블러 적용"""
        return cv2.GaussianBlur(img, (ksize, ksize), 0)

    def random_crop(self, img: np.ndarray, scale: float = 0.85) -> np.ndarray:
        """랜덤 크롭 후 원본 크기로 리사이즈"""
        h, w = img.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)

        top = random.randint(0, h - new_h)
        left = random.randint(0, w - new_w)

        cropped = img[top:top+new_h, left:left+new_w]
        return cv2.resize(cropped, (w, h))

    def color_jitter(self, img: np.ndarray) -> np.ndarray:
        """색상 변형 (Hue, Saturation)"""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)

        # Hue shift
        hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-10, 10)) % 180

        # Saturation
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.8, 1.2), 0, 255)

        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    def generate_augmentations(
        self,
        img: np.ndarray,
        num_augments: int = 10
    ) -> List[Tuple[np.ndarray, str]]:
        """
        하나의 이미지에서 여러 증강 버전 생성

        Returns:
            List of (augmented_image, suffix_name)
        """
        results = []

        # 원본도 포함
        results.append((img.copy(), "orig"))

        # 기본 변환
        results.append((self.horizontal_flip(img), "hflip"))
        results.append((self.vertical_flip(img), "vflip"))

        # 회전
        for angle in [90, 180, 270]:
            results.append((self.rotate(img, angle), f"rot{angle}"))

        # 밝기/대비 변형
        for i, factor in enumerate([0.7, 0.85, 1.15, 1.3]):
            aug = self.adjust_brightness(img, factor)
            results.append((aug, f"bright{i}"))

        for i, factor in enumerate([0.7, 1.3]):
            aug = self.adjust_contrast(img, factor)
            results.append((aug, f"contrast{i}"))

        # 노이즈
        results.append((self.add_noise(img, 0.02), "noise1"))
        results.append((self.add_noise(img, 0.04), "noise2"))

        # 블러
        results.append((self.blur(img, 3), "blur3"))
        results.append((self.blur(img, 5), "blur5"))

        # 크롭
        for i in range(3):
            results.append((self.random_crop(img, 0.85), f"crop{i}"))

        # 색상 변형
        for i in range(2):
            results.append((self.color_jitter(img), f"color{i}"))

        # 복합 변환
        for i in range(5):
            aug = img.copy()

            # 랜덤하게 여러 변환 적용
            if random.random() > 0.5:
                aug = self.horizontal_flip(aug)
            if random.random() > 0.5:
                aug = self.rotate(aug, random.choice([90, 180, 270]))
            if random.random() > 0.5:
                aug = self.adjust_brightness(aug, random.uniform(0.7, 1.3))
            if random.random() > 0.5:
                aug = self.add_noise(aug, random.uniform(0.01, 0.03))
            if random.random() > 0.5:
                aug = self.random_crop(aug, random.uniform(0.8, 0.95))

            results.append((aug, f"combo{i}"))

        # 요청된 개수만큼 반환
        if len(results) > num_augments:
            # 원본은 항상 포함, 나머지는 랜덤 선택
            selected = [results[0]]  # 원본
            selected.extend(random.sample(results[1:], num_augments - 1))
            return selected

        return results[:num_augments]


def augment_dataset(
    input_dir: str,
    output_dir: str,
    multiply: int = 10,
    include_original: bool = True,
):
    """
    폴더 내 모든 이미지를 증강합니다.

    Args:
        input_dir: 입력 이미지 폴더
        output_dir: 출력 폴더
        multiply: 각 이미지당 생성할 증강 이미지 수
        include_original: 원본 이미지도 포함할지
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    augmentor = ImageAugmentor()

    # 지원 확장자
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    for ext in extensions:
        image_files.extend(input_path.glob(ext))

    print(f"입력 이미지: {len(image_files)}개")
    print(f"증강 배수: {multiply}x")
    print(f"예상 출력: {len(image_files) * multiply}개")
    print("-" * 40)

    total_generated = 0

    for img_path in image_files:
        print(f"처리 중: {img_path.name}")

        # 이미지 로드
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [경고] 읽기 실패: {img_path}")
            continue

        # 증강 생성
        augmented = augmentor.generate_augmentations(img, multiply)

        # 저장
        for aug_img, suffix in augmented:
            if suffix == "orig" and not include_original:
                continue

            output_name = f"{img_path.stem}_{suffix}{img_path.suffix}"
            output_file = output_path / output_name
            cv2.imwrite(str(output_file), aug_img)
            total_generated += 1

    print("-" * 40)
    print(f"완료! 총 {total_generated}개 이미지 생성")
    print(f"출력 폴더: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="이미지 증강")

    parser.add_argument('--input', '-i', type=str, required=True,
                        help='입력 이미지 폴더')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='출력 폴더')
    parser.add_argument('--multiply', '-m', type=int, default=10,
                        help='증강 배수 (기본: 10)')
    parser.add_argument('--no-original', action='store_true',
                        help='원본 이미지 제외')

    args = parser.parse_args()

    augment_dataset(
        input_dir=args.input,
        output_dir=args.output,
        multiply=args.multiply,
        include_original=not args.no_original,
    )


if __name__ == "__main__":
    main()
