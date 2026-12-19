# scripts/p1_create_raw_keypoints.py
#
# [기말 프로젝트] 영상 수집표(CSV)를 읽어서, 영상마다
#   유튜브 다운로드 → (시작~끝 초) 구간만 → 배속 보정(슬로모션 → 정상 속도) → MediaPipe 3D 관절 추출
# 을 하고, 클래스별 폴더에 저장한다.
#
#   학습 영상  → data/raw_keypoints/<클래스>/학습_1.npz   (p2_create_dataset.py가 읽는 폴더)
#   테스트 영상 → data/test_keypoints/<클래스>/테스트_1.npz (p4_predict.py가 읽는 폴더)
#
# 사용법
#   1) 수집표(Claude Sheets)를 CSV로 내려받아 data/video_list.csv 로 저장
#   2) python scripts/p1_create_raw_keypoints.py
#   - 이미 추출한 영상은 건너뜀 (다시 하려면 해당 .npz 삭제)
#   - 직접 찍은 영상은 '유튜브 주소' 칸에 파일 경로를 적으면 됨 (예: data/test_videos/archery.mp4)
#   - 끝나면 관절 확인 그림을 results/keypoint_check.png 에 저장 (p1_2_post_processing.py의 함수)

import os
import re
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")
VIDEO_LIST_CSV = os.path.join(ROOT, "data", "video_list.csv")   # [ADDED] 수집표 CSV

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)
os.makedirs(RAW_TEST_DIR, exist_ok=True)

TARGET_FPS = 30     # 추출할 프레임레이트 (실제 시간 기준)

# [ADDED] 수집표의 한글 클래스 이름 → 폴더 이름 (폴더 이름이 곧 라벨이 됨)
CLASS_FOLDERS = {
    "야구 스윙": "baseball_swing",
    "농구 슛": "basketball_shot",
    "축구 킥": "soccer_kick",
    "볼링 투구": "bowling",
    "양궁": "archery",
}

mp_pose = mp.solutions.pose


def new_pose_model():
    # [CHANGED] 영상마다 새로 만듦 → 앞 영상의 추적 정보가 다음 영상에 섞이지 않음
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )


def download_youtube(url):
    yt = YouTube(url)
    vid = getattr(yt, "video_id", "") or "video"
    # 파일 이름: 영상 ID (특수문자·이모지 없이, 같은 영상을 다시 받지 않게)
    filepath = os.path.join(RAW_VIDEO_DIR, f"{vid}.mp4")
    if os.path.exists(filepath):
        print(f"🎬 Already downloaded → {filepath}")
        return filepath
    # progressive mp4 = H.264 video that OpenCV can read (AV1 often fails)
    stream = (yt.streams.filter(progressive=True, file_extension="mp4")
                        .order_by("resolution").desc().first()
              or yt.streams.filter(file_extension="mp4").first())
    stream.download(output_path=RAW_VIDEO_DIR, filename=f"{vid}.mp4")
    print(f"🎬 Downloaded → {filepath}")
    return filepath


def extract_3d_keypoints(video_path, out_path, start=None, end=None, speed=1.0, meta=None):
    """video_path의 start~end 초 구간에서 3D 관절 추출 → out_path(.npz)
    speed: 슬로모션 배수 (정상 1, 4배 슬로모션 4) → 실제 시간 기준 TARGET_FPS가 되게 프레임을 건너뜀"""
    cap = cv2.VideoCapture(video_path)
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):    # [ADDED] phone videos: stand upright (rotation tag)
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not cap.isOpened():
        print(f"❌ OpenCV cannot open the video: {video_path}")
        return False

    src_fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    real_fps = src_fps * speed                     # [CHANGED] 4배 슬로모션 = 실제로는 4배 많은 프레임
    step = max(1, round(real_fps / TARGET_FPS))
    out_fps = real_fps / step
    print(f"   source fps {src_fps:.1f}, slow-motion x{speed} → every {step} frame(s) "
          f"({out_fps:.1f} fps, real time), section {start}~{end} s")

    pose_model = new_pose_model()
    pose_rows = []
    frame_idx = 0     # 영상 전체 기준 프레임 번호
    kept = 0          # 저장한 프레임 번호 (구간 시작 = 0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t = frame_idx / src_fps                    # 이 프레임의 영상 속 시간(초)
        frame_idx += 1
        if start is not None and t < start:
            continue
        if end is not None and t > end:
            break
        if (frame_idx - 1) % step != 0:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": kept,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })
        kept += 1

    cap.release()
    pose_model.close()

    n_person = len(pose_rows) // 33
    print(f"   frames used: {kept}, frames with a person: {n_person} "
          f"({n_person / max(kept, 1):.0%}), length {kept / out_fps:.1f} s")
    if not pose_rows:
        print("❌ No pose detected (video unreadable, wrong section or no person) → nothing saved")
        return False
    if n_person < 30:
        print("⚠ 30 frames(1 s) 미만 → 데이터셋에서 건너뛰게 됨. 구간을 넓혀 주세요")

    df = pd.DataFrame(pose_rows)
    meta = meta or {}
    np.savez(out_path, data=df.to_numpy(), fps=out_fps,
             detected_ratio=n_person / max(kept, 1), **{k: str(v) for k, v in meta.items()})
    print(f"📌 Saved → {out_path}")
    return True


# ==========================================
# [ADDED] 수집표 CSV 읽기
# ==========================================

def parse_seconds(v):
    """수집표의 시작/끝 칸 → 초. 비었거나 '처음'/'끝'이면 None. '2:44' 같은 분:초도 읽음"""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip()
    if s in ("", "처음", "끝"):
        return None
    if ":" in s:                                   # 2:44 → 164초, 1:02:03 → 3723초
        parts = [float(p) for p in s.split(":")]
        sec = 0.0
        for p in parts:
            sec = sec * 60 + p
        return sec
    return float(s)


def read_video_list(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    speed_col = next((c for c in df.columns if c.startswith("배속")), None)

    jobs = []
    for i, r in df.iterrows():
        cls = str(r.get("클래스", "")).strip()
        url = str(r.get("유튜브 주소", "")).strip()
        split = str(r.get("용도", "")).strip()
        status = str(r.get("상태", "")).strip()
        num = str(r.get("번호", f"{i + 1}")).strip()
        row_no = i + 2                                # 수집표의 줄 번호

        if url in ("", "nan", "직접 촬영") or status == "제외":
            continue
        if cls not in CLASS_FOLDERS:
            print(f"⚠ {row_no}번 줄: 모르는 클래스 '{cls}' → 건너뜀")
            continue

        speed = r.get(speed_col) if speed_col else 1.0
        if speed is None or (isinstance(speed, float) and np.isnan(speed)) or str(speed).strip() == "":
            print(f"⚠ {row_no}번 줄 ({cls} {num}): 배속 칸이 비어 있음 → 건너뜀. 정상=1, 4배 슬로모션=4 로 채워 주세요")
            continue

        jobs.append(dict(
            row=row_no, cls=cls, folder=CLASS_FOLDERS[cls], split=split, num=num, url=url,
            start=parse_seconds(r.get("시작(초)")), end=parse_seconds(r.get("끝(초)")),
            speed=float(speed),
        ))
    return jobs


def main():
    if not os.path.exists(VIDEO_LIST_CSV):
        print(f"❌ 수집표 CSV가 없음: {VIDEO_LIST_CSV}\n   수집표를 CSV로 내려받아 이 이름으로 저장해 주세요")
        sys.exit(1)

    jobs = read_video_list(VIDEO_LIST_CSV)
    print(f"\n추출할 영상: {len(jobs)}개\n")
    ok, fail = 0, []

    for j in jobs:
        base = RAW_KEYPOINT_DIR if j["split"] == "학습" else RAW_TEST_DIR   # 테스트, 테스트(직접촬영)
        out_dir = os.path.join(base, j["folder"])
        os.makedirs(out_dir, exist_ok=True)
        name = re.sub(r"\s+", "_", j["num"])                             # 학습 1 → 학습_1
        out_path = os.path.join(out_dir, f"{name}.npz")

        print(f"[{j['row']}번 줄] {j['cls']} / {j['split']} / {j['num']}")
        if os.path.exists(out_path):
            print(f"   이미 있음 → 건너뜀 ({out_path})")
            ok += 1
            continue
        try:
            local = j["url"] if os.path.isabs(j["url"]) else os.path.join(ROOT, j["url"])
            if os.path.exists(local):                                    # 직접 찍은 영상 (내 컴퓨터 파일, 프로젝트 기준 경로 가능)
                video_path = local
            else:
                video_path = download_youtube(j["url"])
            if extract_3d_keypoints(video_path, out_path, j["start"], j["end"], j["speed"],
                                    meta=dict(cls=j["cls"], split=j["split"], url=j["url"],
                                              start=j["start"], end=j["end"], speed=j["speed"])):
                ok += 1
            else:
                fail.append(j)
        except Exception as e:                                           # 한 영상이 실패해도 나머지는 계속
            print(f"❌ 실패: {e}")
            fail.append(j)
        print()

    print("=" * 50)
    print(f"완료 {ok}개 / 실패 {len(fail)}개")
    for j in fail:
        print(f"  ❌ {j['row']}번 줄: {j['cls']} {j['num']} ({j['url']})")
    print("성공한 줄은 수집표의 상태를 '추출 완료'로 바꿔 주세요.")

    # [ADDED] 추출 결과를 그림으로 확인 (results/keypoint_check.png, 테스트가 있으면 _test.png도)
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from p1_2_post_processing import draw_keypoint_check
        print("\n관절 확인 그림 만드는 중...")
        draw_keypoint_check("train")
        draw_keypoint_check("test")
    except Exception as e:                                               # 그림이 실패해도 추출 결과는 그대로
        print(f"⚠ 관절 확인 그림을 못 만듦: {e}")


if __name__ == "__main__":
    main()
