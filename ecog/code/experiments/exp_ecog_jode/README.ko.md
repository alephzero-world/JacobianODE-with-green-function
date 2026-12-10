# 16채널 ECoG: JODE 대 output-only sODE

`export_h1_consensus_epochs.m`가 만든 MATLAB v7.3 파일을 직접 읽어, 동일한 초기 가중치와 split으로 vanilla JacobianODE와 output-only scaled JacobianODE를 비교한다. 실제 학습은 명시적인 `train` 명령에서만 시작한다.

## 입력 계약

- 폴더: `NREM/`, `REM/`
- 파일: `H1_NREM_interval01_epoch01.mat` 형식
- 필수 변수: `X_epoch`, `fs`, `originalChannels`
- `X_epoch`는 exporter의 `16 x 4000`뿐 아니라 채널 수와 metadata가 일치하는 임의 길이를 허용한다.
- 내부 배열은 항상 `[window, time, channel]`이다.
- MATLAB v7.3의 HDF5 축 순서는 metadata의 채널 수로 판별한다.

같은 consensus interval의 epoch는 항상 같은 train/validation/test split에 배정된다. 이 규칙은 인접한 4초 epoch가 서로 다른 split에 들어가는 누수를 막기 위한 최소 안전장치이다. REM/NREM label은 모델 입력이 아니라 split 층화와 결과 metadata에만 사용한다.

## 모델

네트워크 raw 출력 `A(x)`는 `n x n`이다. 입력은 두 모델 모두 원 채널 좌표이다.

- JODE: `J(x)=A(x)`
- output-only sODE: `J(x)=D A(x)`, `D=diag(train-only channel ranges)`

이는 input+output 좌표변환 `D A D^-1`이 아니다. 두 arm은 seed별 raw MLP 초기화, window, batch 순서, loop 표본과 optimizer 설정을 공유한다.

## 기본 pilot

- 원본 `1000 Hz`를 anti-alias polyphase filter로 `250 Hz`로 downsample
- 125점(0.5초) non-overlapping window, 75점 warmup/50점 free prediction
- `16 -> 256 -> 256 -> 256` SiLU MLP
- FP64, AdamW, learning rate `3e-4`, weight decay `1e-4`, batch 8
- gradient global-norm clip `1.0`, AdamW 적용 후 물리-output update budget `1e-6`
- 실제 parameter-update clip은 JODE `1e-6`, sODE `1e-6 / max(train-only channel range)`로 두어 `D`에 의한 물리 Jacobian 증폭을 보정
- RK4 substep 4, anchor/line Gauss-Legendre 16/24점
- loop weight `0.001`, vertex 20
- seed 42–46, maximum 200 epoch, validation plateau 종료
- teacher forcing은 총 1400 optimizer step에 걸쳐 1에서 0으로 감소

## 명령

저장소 루트에서 데이터 경로만 실제 export 폴더로 바꾼다.

```powershell
python RUN_ECOG_JODE.py inspect
python RUN_ECOG_JODE.py check --device cpu --arm both
python RUN_ECOG_JODE.py train --config code/experiments/exp_ecog_jode/configs/gpu_smoke.json --device gpu --arm both --output /persistent/ecog-one-epoch-smoke
python RUN_ECOG_JODE.py train --config code/experiments/exp_ecog_jode/configs/rem_interval01.json --device gpu --arm both --output /persistent/ecog-rem-interval01
python RUN_ECOG_JODE.py train --device gpu --arm both --output /persistent/ecog-pilot
```

`inspect`는 파일 metadata, split과 window shape만 출력하며 JAX를 import하거나 학습하지 않는다. `train`은 새 timestamp output을 만들고 각 seed/arm에 다음을 저장한다.

- `best_params.npz`: 레이어별 weight/bias
- `history.csv`: epoch별 loss와 validation MSE
- `metrics.json`: raw/scaled 및 채널별 val/test MSE, finite rollout 비율
- `predictions.npz`: val/test truth와 prediction
- `dynamics.npz`: 평가 trajectory의 raw network output `A_theta(x)`, 물리 Jacobian `J_theta(x)`, anchor-conditioned vector field
- `dynamics_metadata.json`: dynamics 배열의 checkpoint, window와 시간·채널 provenance
- 상위 폴더의 `model_comparison.png`, `channel_quality.png`
- `status.json`: arm별 running/complete/failed 상태와 실패 traceback
- `progress.json`: epoch, optimizer step, 현재/최적 validation MSE와 경과 시간
- `last_params.npz`: 마지막으로 정상 완료된 epoch의 파라미터
- `input_sha256.json`: 사용한 모든 epoch 파일의 SHA-256
- `source_revision.json`: 실행한 Git commit

기본 split은 stage별 interval을 무작위화한 `5:2:2`이다. 현재 자료에서는 REM `10/4/4`, NREM `4/2/2` interval이 train/validation/test에 들어간다. `--resume`은 `status.json`이 complete인 seed/arm을 건너뛴다.

`--resume`은 기존 config, 데이터 요약, 입력 SHA-256, source commit과 channel range가 모두 같은 경우에만 허용된다. 중단된 arm은 처음부터 다시 학습하지만, `progress.json`, `history.csv`, `last_params.npz`로 중단 직전의 정상 epoch를 확인할 수 있다. optimizer state까지 복원하는 이어학습은 현재 구현하지 않는다.

## 환경

Vast.ai Linux GPU에서는 저장소 루트에서 `bash SETUP_ECOG_JODE_GPU.sh 12`를 실행한다. CUDA 13 driver 조건을 충족하는 image만 인자 `13`을 사용한다. 설치 스크립트는 JAX가 실제 GPU backend를 보는지 확인한다. 학습 전에는 `inspect`, `check`와 아래 테스트로 입력 계약과 한 batch forward/backward를 확인한다.

```powershell
cd code
python -m pytest experiments/exp_ecog_jode/tests -q
```

현재 단계는 scaling benchmark까지만 구현한다. Green response, H1/H2 통계 검정과 이벤트 분석은 포함하지 않는다.
