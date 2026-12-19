# 스포츠 동작 5종 분류 (관절 좌표 기반)

도구(배트, 공, 활) 없이 몸의 움직임만으로 5가지 동작을 구분합니다.

- 야구 스윙 / 농구 슛 / 축구 킥 / 볼링 투구 / 양궁

비슷한 동작끼리 어떻게 구분되는지 확인하는 것이 목표입니다. 예를 들어 야구 스윙과 농구 슛은 팔을 위로 드는 점이 닮았고, 볼링 투구와 축구 킥은 한 발을 내딛는 점이 닮았습니다.

## 결과 요약

| 실험 | 내용 | 검증 정확도 |
| --- | --- | --- |
| E0 | 수업 MLP (기준) | 0.595 |
| E1 | E0 + 관절 전처리 | 0.651 |
| E2 | E1 + 데이터 증강 (4배) | 0.821 |
| E3 | E2 데이터 + 1D CNN (최종 모델) | 0.810 |

- 테스트 (1초 창 86개, seed 3회 합산): E2 0.888, E3 0.891
- 최종 모델은 E3입니다. 검증 정확도는 E2와 같은 수준이고, 파라미터는 MLP의 약 1/7(52,613개, MLP 388,869개)입니다.

### 실험 비교

![실험 비교](results/experiment_comparison.png)

### 테스트 결과

![테스트 요약](results/test/test_summary.png)

![E3 테스트 혼동 행렬](results/test/confusion_matrix_E3.png)

## 환경

- Python 3.9 (작성 환경)
- 설치 목록은 `requirements.txt`에 버전을 고정해 두었습니다.

## 설치

```bash
git clone https://github.com/kjw06171/Artificial-Intelligence-and-Machune-Learning-Final_Project.git
cd Artificial-Intelligence-and-Machune-Learning-Final_Project
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 저장소 구성

```
scripts/        실행 코드 (p1 ~ p4)
utils/          3D 관절 뷰어 (viser_test.py)
data/
  video_list.csv        영상 목록 (유튜브 주소와 구간)
  raw_keypoints/        학습 영상의 관절 좌표 (npz)
  test_keypoints/       테스트 영상의 관절 좌표 (npz)
checkpoints/    학습된 모델 (E0~E3, seed 42·43·44)
results/        실험 표, 그림, 테스트 결과 (데모 영상은 포함하지 않음)
```

## 데이터

- 학습 영상 35개와 테스트 영상 15개(유튜브 10개 + 직접 촬영 5개) 중 유튜브 영상의 주소와 구간은 `data/video_list.csv`에 있습니다.
- 원본 영상은 저장소에 올리지 않았습니다. 관절 좌표(npz)는 포함되어 있어서 p1을 건너뛰고 바로 재현할 수 있습니다.
- 직접 촬영한 테스트 영상 5개는 저장소에 없습니다. 원본을 다시 만들려면 `data/test_videos/{클래스}.mp4`로 직접 넣어야 합니다.

### 관절 확인 그림

영상마다 동작의 3순간(1/4 · 1/2 · 3/4 지점) 관절을 한 칸에 겹쳐 그렸습니다. 연한 색에서 진한 색으로 갈수록 시간이 흐릅니다.

![학습 영상 관절 확인](results/keypoint_check.png)

![테스트 영상 관절 확인](results/keypoint_check_test.png)

## 실행 순서

저장소 최상위 폴더에서 실행합니다.

```bash
python scripts/p1_create_raw_keypoints.py   # 영상 → 관절 좌표 (원본 영상 필요, 생략 가능)
python scripts/p1_2_post_processing.py      # 관절 확인 그림
python scripts/p2_create_dataset.py         # 전처리 · 증강 · 데이터셋 생성
python scripts/p3_train_mlp.py              # E0~E3 학습
python scripts/p4_predict.py                # 테스트 평가 · 데모 영상 생성
```

- 관절 좌표(npz)가 저장소에 있으므로 `p1`은 건너뛰고 `p1_2 → p2 → p3 → p4` 순서만으로 재현할 수 있습니다.
- 데모 영상(`results/demo/demo_all.mp4`)은 저장소에 없습니다. `p4`를 실행하면 원본 영상 위에 예측을 그려 만들어지므로, 원본 영상이 있어야 합니다.

## 재현 설정

- 시드: 42, 43, 44 (세 번 실행한 평균 ± 표준편차)
- 입력: 1초(30프레임) 창, 15프레임씩 겹치게 이동 → 입력 크기 (N, 30, 99)
- 데이터 나누기: 영상 단위로 나눔 (클래스마다 학습 6 / 검증 1 / 테스트 3). 같은 유튜브 채널이 학습과 테스트에 겹치지 않음
- 학습: Adam (lr 0.001), batch 16, epoch 30, CrossEntropy, 검증 정확도가 가장 높은 epoch 저장

## 한계

- 정면에서 찍은 영상, 도구 없이 흉내 낸 동작, 아이의 동작에서 틀리는 경우가 많습니다.
- 학습 영상 대부분이 옆이나 뒤에서 찍은 영상이라, 정면 촬영 조건에는 약합니다.
