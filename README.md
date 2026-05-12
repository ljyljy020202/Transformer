# Transformer from Scratch (PyTorch)

딥러닝 스터디 과제로 작성한 **Transformer 핵심 모듈 직접 구현** 프로젝트입니다.  
PyTorch의 `nn.Transformer`를 그대로 사용하지 않고, Attention/Encoder 블록을 직접 구성했습니다.

## 구현 목표

- Transformer 구조를 코드 레벨로 이해
- 마스크 처리(`padding mask`, `causal mask`) 원리 확인
- 최소 학습 루프까지 포함해 실제 동작 검증

## 구현 내용

`transformer.py`에 아래 모듈이 포함되어 있습니다.

1. `PositionalEncoding` (Sinusoidal)
2. `ScaledDotProductAttention`
3. `MultiHeadAttention`
4. `PositionwiseFeedForward`
5. `EncoderLayer` (Residual + LayerNorm)
6. `TransformerEncoder` (encoder-only)
7. `generate_causal_mask` 함수
8. Shape smoke test + toy training loop

## 프로젝트 구조

```text
.
├── transformer.py
└── README.md
```

## 실행 환경

- Python 3.10+
- PyTorch 2.x

## 실행 방법

프로젝트 루트에서 아래 명령어를 실행합니다.

```bash
python3 transformer.py
```

## 실행 시 확인되는 항목

스크립트를 실행하면 순서대로 다음을 수행합니다.

1. `smoke_test_shapes()`
- 출력 텐서 shape 검증
- attention 텐서 shape 검증

2. `demo_causal_mask()`
- causal mask(미래 토큰 차단) 시각적 확인

3. `train_toy_task()`
- toy 데이터 분류 학습
- step별 `loss`, `acc` 로그 출력

## 코드 설명 요약

### 1) Positional Encoding
입력 임베딩에 위치 정보를 더해 순서 정보를 학습 가능하게 만듭니다.

### 2) Scaled Dot-Product Attention
`QK^T / sqrt(d_k)`로 score를 만들고 softmax로 attention weight를 계산합니다.  
마스크된 위치는 `-inf` 처리해 확률이 0에 가깝게 됩니다.

### 3) Multi-Head Attention
임베딩 차원을 여러 head로 나눈 뒤 병렬 attention을 수행하고 다시 concat합니다.  
다양한 표현 공간에서 관계를 포착할 수 있습니다.

### 4) Encoder Layer
- Self-Attention
- Add & LayerNorm
- Feed-Forward
- Add & LayerNorm

구조를 따릅니다.

### 5) Padding Mask
패딩 토큰이 attention 및 pooling에 영향 주지 않도록 마스크를 적용합니다.

## 참고

- 본 코드는 **학습/이해 목적**의 최소 구현입니다.
- 실제 대규모 학습에서는 스케줄러, mixed precision, 더 정교한 데이터 파이프라인이 필요합니다.

## 향후 확장 아이디어

- Decoder 블록 추가
- Encoder-Decoder 전체 Transformer 구현
- 실제 NLP 데이터셋으로 학습/평가
- Attention map 시각화

## 라이선스

스터디/학습 목적 자유 사용.
