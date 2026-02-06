"""
Semi-Supervised Training Pipeline for YOLO Defect Detection

라벨링된 데이터 + 라벨 없는 데이터를 함께 사용하여 학습합니다.
Pseudo-labeling 방식을 사용합니다.

사용법:
    python scripts/semi_supervised_train.py --config training_config.yaml

    또는 직접 실행:
    python scripts/semi_supervised_train.py \
        --base-model best.pt \
        --labeled-images data/labeled/images \
        --labeled-labels data/labeled/labels \
        --unlabeled-images data/unlabeled \
        --output-dir runs/semi_supervised
"""

import argparse
import shutil
import yaml
from pathlib import Path
from datetime import datetime
from typing import Optional

from ultralytics import YOLO


class SemiSupervisedTrainer:
    """Semi-supervised training pipeline using pseudo-labeling."""

    def __init__(
        self,
        base_model: str,
        labeled_images: str,
        labeled_labels: str,
        unlabeled_images: str,
        output_dir: str = "runs/semi_supervised",
        class_names: list = None,
    ):
        self.base_model_path = base_model
        self.labeled_images = Path(labeled_images)
        self.labeled_labels = Path(labeled_labels)
        self.unlabeled_images = Path(unlabeled_images)
        self.output_dir = Path(output_dir)
        self.class_names = class_names or ["thread", "needle"]

        # 작업 디렉토리 생성
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.work_dir = self.output_dir / self.timestamp
        self.work_dir.mkdir(parents=True, exist_ok=True)

        # 현재 모델
        self.model = YOLO(base_model)

        print(f"[INFO] 작업 디렉토리: {self.work_dir}")
        print(f"[INFO] 기본 모델: {base_model}")
        print(f"[INFO] 라벨 데이터: {labeled_images}")
        print(f"[INFO] 비라벨 데이터: {unlabeled_images}")

    def generate_pseudo_labels(
        self,
        confidence_threshold: float = 0.7,
        iteration: int = 0,
    ) -> Path:
        """
        라벨 없는 이미지에 대해 pseudo-label을 생성합니다.

        Args:
            confidence_threshold: 이 값 이상의 confidence만 라벨로 사용
            iteration: 현재 iteration 번호 (로깅용)

        Returns:
            생성된 pseudo-label 디렉토리 경로
        """
        print(f"\n[STEP] Pseudo-label 생성 (confidence >= {confidence_threshold})")

        pseudo_dir = self.work_dir / f"pseudo_iter_{iteration}"
        pseudo_images = pseudo_dir / "images"
        pseudo_labels = pseudo_dir / "labels"
        pseudo_images.mkdir(parents=True, exist_ok=True)
        pseudo_labels.mkdir(parents=True, exist_ok=True)

        # 예측 수행
        results = self.model.predict(
            source=str(self.unlabeled_images),
            conf=confidence_threshold,
            save=False,
            verbose=False,
        )

        accepted_count = 0
        total_count = 0

        for result in results:
            total_count += 1
            image_path = Path(result.path)

            # Detection이 있는 경우만 처리
            if result.boxes is not None and len(result.boxes) > 0:
                # confidence 필터링
                boxes = result.boxes
                mask = boxes.conf >= confidence_threshold

                if mask.any():
                    # 이미지 복사
                    dest_image = pseudo_images / image_path.name
                    shutil.copy(image_path, dest_image)

                    # YOLO 형식 라벨 생성
                    label_file = pseudo_labels / f"{image_path.stem}.txt"
                    with open(label_file, 'w') as f:
                        for i in range(len(boxes)):
                            if mask[i]:
                                cls = int(boxes.cls[i])
                                # xywh normalized
                                x, y, w, h = boxes.xywhn[i].tolist()
                                f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

                    accepted_count += 1

        print(f"[INFO] 총 {total_count}개 이미지 중 {accepted_count}개에서 pseudo-label 생성")

        return pseudo_dir

    def create_combined_dataset(
        self,
        pseudo_dir: Path,
        val_split: float = 0.1,
    ) -> Path:
        """
        라벨 데이터와 pseudo-label 데이터를 합친 데이터셋을 생성합니다.

        Args:
            pseudo_dir: pseudo-label 디렉토리
            val_split: validation 데이터 비율

        Returns:
            생성된 dataset.yaml 경로
        """
        print(f"\n[STEP] 통합 데이터셋 생성")

        combined_dir = self.work_dir / "combined_dataset"
        train_images = combined_dir / "train" / "images"
        train_labels = combined_dir / "train" / "labels"
        val_images = combined_dir / "val" / "images"
        val_labels = combined_dir / "val" / "labels"

        for d in [train_images, train_labels, val_images, val_labels]:
            d.mkdir(parents=True, exist_ok=True)

        # 라벨 데이터 복사
        labeled_image_files = list(self.labeled_images.glob("*.[jJ][pP][gG]")) + \
                              list(self.labeled_images.glob("*.[pP][nN][gG]"))

        print(f"[INFO] 라벨 데이터: {len(labeled_image_files)}개")

        # Validation split
        val_count = int(len(labeled_image_files) * val_split)
        val_files = labeled_image_files[:val_count]
        train_files = labeled_image_files[val_count:]

        # Train 데이터 복사 (labeled)
        for img_path in train_files:
            shutil.copy(img_path, train_images / img_path.name)
            label_path = self.labeled_labels / f"{img_path.stem}.txt"
            if label_path.exists():
                shutil.copy(label_path, train_labels / label_path.name)

        # Val 데이터 복사
        for img_path in val_files:
            shutil.copy(img_path, val_images / img_path.name)
            label_path = self.labeled_labels / f"{img_path.stem}.txt"
            if label_path.exists():
                shutil.copy(label_path, val_labels / label_path.name)

        # Pseudo-label 데이터 복사 (train only)
        pseudo_images_dir = pseudo_dir / "images"
        pseudo_labels_dir = pseudo_dir / "labels"

        pseudo_count = 0
        if pseudo_images_dir.exists():
            for img_path in pseudo_images_dir.glob("*"):
                # 중복 방지를 위해 prefix 추가
                new_name = f"pseudo_{img_path.name}"
                shutil.copy(img_path, train_images / new_name)

                label_path = pseudo_labels_dir / f"{img_path.stem}.txt"
                if label_path.exists():
                    shutil.copy(label_path, train_labels / f"pseudo_{label_path.name}")
                    pseudo_count += 1

        print(f"[INFO] Pseudo-label 데이터: {pseudo_count}개")
        print(f"[INFO] 총 Train: {len(train_files) + pseudo_count}개, Val: {len(val_files)}개")

        # dataset.yaml 생성
        dataset_yaml = combined_dir / "dataset.yaml"
        dataset_config = {
            'path': str(combined_dir.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'names': {i: name for i, name in enumerate(self.class_names)},
        }

        with open(dataset_yaml, 'w') as f:
            yaml.dump(dataset_config, f, default_flow_style=False)

        return dataset_yaml

    def train(
        self,
        dataset_yaml: Path,
        epochs: int = 30,
        batch_size: int = 16,
        image_size: int = 640,
        learning_rate: float = 0.001,
        iteration: int = 0,
    ) -> str:
        """
        모델을 학습합니다.

        Returns:
            학습된 best.pt 경로
        """
        print(f"\n[STEP] 모델 학습 (epochs={epochs}, lr={learning_rate})")

        results = self.model.train(
            data=str(dataset_yaml),
            epochs=epochs,
            batch=batch_size,
            imgsz=image_size,
            lr0=learning_rate,
            lrf=0.01,  # 최종 learning rate 비율
            project=str(self.work_dir),
            name=f"train_iter_{iteration}",
            exist_ok=True,
            pretrained=True,
            verbose=True,
        )

        best_model_path = self.work_dir / f"train_iter_{iteration}" / "weights" / "best.pt"
        return str(best_model_path)

    def run_self_training(
        self,
        iterations: int = 3,
        initial_confidence: float = 0.8,
        confidence_decay: float = 0.05,
        epochs_per_iteration: int = 20,
        batch_size: int = 16,
        image_size: int = 640,
        learning_rate: float = 0.001,
    ):
        """
        Self-training loop을 실행합니다.

        Args:
            iterations: 반복 횟수
            initial_confidence: 초기 confidence threshold
            confidence_decay: 매 iteration마다 confidence 감소량
            epochs_per_iteration: iteration당 학습 epochs
            batch_size: 배치 크기
            image_size: 입력 이미지 크기
            learning_rate: 학습률
        """
        print("=" * 60)
        print("Semi-Supervised Self-Training 시작")
        print("=" * 60)

        current_confidence = initial_confidence

        for i in range(iterations):
            print(f"\n{'='*60}")
            print(f"Iteration {i+1}/{iterations}")
            print(f"{'='*60}")

            # 1. Pseudo-label 생성
            pseudo_dir = self.generate_pseudo_labels(
                confidence_threshold=current_confidence,
                iteration=i,
            )

            # 2. 데이터셋 합치기
            dataset_yaml = self.create_combined_dataset(pseudo_dir)

            # 3. 학습
            best_model = self.train(
                dataset_yaml=dataset_yaml,
                epochs=epochs_per_iteration,
                batch_size=batch_size,
                image_size=image_size,
                learning_rate=learning_rate,
                iteration=i,
            )

            # 4. 모델 업데이트
            self.model = YOLO(best_model)

            # 5. Confidence threshold 감소
            current_confidence = max(0.5, current_confidence - confidence_decay)

            print(f"\n[INFO] Iteration {i+1} 완료")
            print(f"[INFO] 다음 confidence threshold: {current_confidence:.2f}")

        # 최종 모델 복사
        final_model = self.work_dir / "best_final.pt"
        shutil.copy(best_model, final_model)

        print("\n" + "=" * 60)
        print("학습 완료!")
        print(f"최종 모델: {final_model}")
        print("=" * 60)

        return str(final_model)

    def run_single_iteration(
        self,
        confidence_threshold: float = 0.7,
        epochs: int = 30,
        batch_size: int = 16,
        image_size: int = 640,
        learning_rate: float = 0.001,
    ):
        """
        단일 pseudo-labeling + 학습을 수행합니다.
        Self-training loop 없이 한 번만 실행합니다.
        """
        print("=" * 60)
        print("Single Iteration Semi-Supervised Training")
        print("=" * 60)

        # 1. Pseudo-label 생성
        pseudo_dir = self.generate_pseudo_labels(
            confidence_threshold=confidence_threshold,
            iteration=0,
        )

        # 2. 데이터셋 합치기
        dataset_yaml = self.create_combined_dataset(pseudo_dir)

        # 3. 학습
        best_model = self.train(
            dataset_yaml=dataset_yaml,
            epochs=epochs,
            batch_size=batch_size,
            image_size=image_size,
            learning_rate=learning_rate,
            iteration=0,
        )

        # 최종 모델 복사
        final_model = self.work_dir / "best_final.pt"
        shutil.copy(best_model, final_model)

        print("\n" + "=" * 60)
        print("학습 완료!")
        print(f"최종 모델: {final_model}")
        print("=" * 60)

        return str(final_model)


def load_config(config_path: str) -> dict:
    """YAML 설정 파일을 로드합니다."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Semi-Supervised YOLO Training Pipeline"
    )

    # 설정 파일 또는 직접 인자
    parser.add_argument(
        '--config', '-c',
        type=str,
        help='설정 파일 경로 (training_config.yaml)',
    )

    # 직접 인자
    parser.add_argument('--base-model', type=str, default='best.pt',
                        help='기본 모델 경로')
    parser.add_argument('--labeled-images', type=str,
                        help='라벨링된 이미지 디렉토리')
    parser.add_argument('--labeled-labels', type=str,
                        help='라벨 파일 디렉토리')
    parser.add_argument('--unlabeled-images', type=str,
                        help='라벨 없는 이미지 디렉토리')
    parser.add_argument('--output-dir', type=str, default='runs/semi_supervised',
                        help='출력 디렉토리')

    # 학습 파라미터
    parser.add_argument('--mode', type=str, choices=['single', 'self-training'],
                        default='single', help='학습 모드')
    parser.add_argument('--iterations', type=int, default=3,
                        help='Self-training 반복 횟수')
    parser.add_argument('--confidence', type=float, default=0.7,
                        help='Pseudo-label confidence threshold')
    parser.add_argument('--epochs', type=int, default=30,
                        help='학습 epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='배치 크기')
    parser.add_argument('--image-size', type=int, default=640,
                        help='입력 이미지 크기')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                        help='학습률')

    args = parser.parse_args()

    # 설정 로드
    if args.config:
        config = load_config(args.config)
    else:
        if not all([args.labeled_images, args.labeled_labels, args.unlabeled_images]):
            parser.error("--config 또는 --labeled-images, --labeled-labels, --unlabeled-images 필요")

        config = {
            'base_model': args.base_model,
            'labeled_images': args.labeled_images,
            'labeled_labels': args.labeled_labels,
            'unlabeled_images': args.unlabeled_images,
            'output_dir': args.output_dir,
            'mode': args.mode,
            'iterations': args.iterations,
            'confidence': args.confidence,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'image_size': args.image_size,
            'learning_rate': args.learning_rate,
        }

    # Trainer 생성
    trainer = SemiSupervisedTrainer(
        base_model=config['base_model'],
        labeled_images=config['labeled_images'],
        labeled_labels=config['labeled_labels'],
        unlabeled_images=config['unlabeled_images'],
        output_dir=config.get('output_dir', 'runs/semi_supervised'),
        class_names=config.get('class_names', ['thread', 'needle']),
    )

    # 학습 실행
    mode = config.get('mode', 'single')

    if mode == 'self-training':
        trainer.run_self_training(
            iterations=config.get('iterations', 3),
            initial_confidence=config.get('confidence', 0.8),
            epochs_per_iteration=config.get('epochs', 20),
            batch_size=config.get('batch_size', 16),
            image_size=config.get('image_size', 640),
            learning_rate=config.get('learning_rate', 0.001),
        )
    else:
        trainer.run_single_iteration(
            confidence_threshold=config.get('confidence', 0.7),
            epochs=config.get('epochs', 30),
            batch_size=config.get('batch_size', 16),
            image_size=config.get('image_size', 640),
            learning_rate=config.get('learning_rate', 0.001),
        )


if __name__ == "__main__":
    main()
