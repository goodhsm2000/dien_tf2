# -*- coding: utf-8 -*-
# ============================================================
# DIEN/DIN family training & testing script with speed metrics
# - CPU/GPU auto or forced by env (BENCH_DEVICE)
# - Warmup, repeated runs (BENCH_WARMUP, BENCH_REPEAT)
# - Thread pinning (TF_NUM_INTRAOP_THREADS / TF_NUM_INTEROP_THREADS / OMP_NUM_THREADS)
# - Percentile latency stats, FPS
# - Bench subcommand: run the same test on CPU and GPU (if available)
# ============================================================

import os

# ---------- Stable runtime defaults (override via env) ----------
# Reduce TF C++ log noise (0=all, 1=info, 2=warning, 3=error)
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
# oneDNN (MKL-DNN) on/off. Keep consistent across runs for fair compare.
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '1')
# Threading (adjust to your CPU). If unset or '0', TF default is used.
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '8')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '8')
# -------- Bench "mode" controls ----------
# Device: 'auto' (default), 'cpu', or 'gpu'
os.environ.setdefault('BENCH_DEVICE', 'auto')
# Skip timing for the first N batches (graph warmup, cache fill)
os.environ.setdefault('BENCH_WARMUP', '50')
# Repeat the full timing pass this many times to reduce variance
os.environ.setdefault('BENCH_REPEAT', '3')
# ----------------------------------------------------------------

import sys
import time
import random
import numpy
import numpy as np

from data_iterator import DataIterator
from model import *
from utils import *

# --- TensorFlow 2.x 호환: TF1 세션/그래프 API 사용 ---
import tensorflow as _tf
if _tf.__version__.startswith('2'):
    import tensorflow.compat.v1 as tf
    tf.disable_eager_execution()
else:
    tf = _tf
# -----------------------------------------------------

EMBEDDING_DIM = 18
HIDDEN_SIZE = 18 * 2
ATTENTION_SIZE = 18 * 2
best_auc = 0.0


def _ensure_dir(path):
    """모델 저장할 디렉토리가 없으면 생성."""
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def _device_summary():
    """사용 중인 디바이스 요약 문자열(GPU 있으면 GPU, 없으면 CPU)."""
    try:
        gpus = _tf.config.list_physical_devices('GPU')
    except Exception:
        gpus = []
    if gpus:
        names = []
        for i, gpu in enumerate(gpus):
            names.append(getattr(gpu, 'name', f'GPU:{i}'))
        return f"GPU (count={len(gpus)}): " + ", ".join(names)
    return "CPU (no visible GPU)"


def _has_gpu():
    try:
        return len(_tf.config.list_physical_devices('GPU')) > 0
    except Exception:
        return False


def prepare_data(input, target, maxlen=None, return_neg=False):
    """
    입력 포맷 가정:
      input[i] = [uid, mid, cat, seq_mid, seq_cat, neg_seq_mid, neg_seq_cat]
    """
    # 시퀀스 길이는 보통 아이템 시퀀스(mid)를 기준으로 잡는 것이 명확함
    lengths_x = [len(inp[3]) for inp in input]
    seqs_mid = [inp[3] for inp in input]
    seqs_cat = [inp[4] for inp in input]
    noclk_seqs_mid = [inp[5] for inp in input]
    noclk_seqs_cat = [inp[6] for inp in input]

    if maxlen is not None:
        new_seqs_mid, new_seqs_cat = [], []
        new_noclk_seqs_mid, new_noclk_seqs_cat = [], []
        new_lengths_x = []
        for l_x, inp in zip(lengths_x, input):
            if l_x > maxlen:
                start = l_x - maxlen
                new_seqs_mid.append(inp[3][start:])
                new_seqs_cat.append(inp[4][start:])
                new_noclk_seqs_mid.append(inp[5][start:])
                new_noclk_seqs_cat.append(inp[6][start:])
                new_lengths_x.append(maxlen)
            else:
                new_seqs_mid.append(inp[3])
                new_seqs_cat.append(inp[4])
                new_noclk_seqs_mid.append(inp[5])
                new_noclk_seqs_cat.append(inp[6])
                new_lengths_x.append(l_x)
        lengths_x = new_lengths_x
        seqs_mid = new_seqs_mid
        seqs_cat = new_seqs_cat
        noclk_seqs_mid = new_noclk_seqs_mid
        noclk_seqs_cat = new_noclk_seqs_cat

    # 빈 배치 방어: 호출부 언패킹 수에 맞춰 None 튜플 반환
    if len(lengths_x) < 1:
        return (None,) * (10 if return_neg else 8)

    n_samples = len(seqs_mid)
    maxlen_x = numpy.max(lengths_x)
    # 부정 샘플 수 추정 (neg 시퀀스: [L, neg_k])
    if noclk_seqs_mid and len(noclk_seqs_mid[0]) > 0:
        neg_samples = len(noclk_seqs_mid[0][0])
    else:
        neg_samples = 0

    mid_his = numpy.zeros((n_samples, maxlen_x), dtype='int64')
    cat_his = numpy.zeros((n_samples, maxlen_x), dtype='int64')
    mid_mask = numpy.zeros((n_samples, maxlen_x), dtype='float32')

    if neg_samples > 0:
        noclk_mid_his = numpy.zeros((n_samples, maxlen_x, neg_samples), dtype='int64')
        noclk_cat_his = numpy.zeros((n_samples, maxlen_x, neg_samples), dtype='int64')
    else:
        noclk_mid_his = None
        noclk_cat_his = None

    for idx, (s_x, s_y, no_sx, no_sy) in enumerate(zip(seqs_mid, seqs_cat, noclk_seqs_mid, noclk_seqs_cat)):
        L = lengths_x[idx]
        mid_mask[idx, :L] = 1.0
        mid_his[idx, :L] = s_x
        cat_his[idx, :L] = s_y
        if neg_samples > 0:
            noclk_mid_his[idx, :L, :] = no_sx
            noclk_cat_his[idx, :L, :] = no_sy

    uids = numpy.array([inp[0] for inp in input])
    mids = numpy.array([inp[1] for inp in input])
    cats = numpy.array([inp[2] for inp in input])

    if return_neg:
        return (
            uids, mids, cats, mid_his, cat_his, mid_mask,
            numpy.array(target), numpy.array(lengths_x),
            noclk_mid_his, noclk_cat_his
        )
    else:
        return (
            uids, mids, cats, mid_his, cat_his, mid_mask,
            numpy.array(target), numpy.array(lengths_x)
        )


def eval(sess, test_data, model, model_path,
         measure_speed=False, warmup_batches=0, speed_tag="TEST"):
    """
    평가 + (옵션) 속도 측정.
    - measure_speed=True이면 모델 forward(session.run) 구간만 시간 측정.
    - warmup_batches: 앞의 몇 배치는 속도 계산에서 제외(워밍업).
    """
    loss_sum = 0.0
    accuracy_sum = 0.0
    aux_loss_sum = 0.0
    nums = 0
    stored_arr = []

    # 속도 측정용 변수
    total_fwd_time_s = 0.0
    batch_times_ms = []
    measured_batches = 0
    measured_samples = 0
    total_batches = 0
    dev_str_printed = False

    for src, tgt in test_data:
        out = prepare_data(src, tgt, return_neg=True)
        if out[0] is None:  # 빈 배치 방어
            continue
        (uids, mids, cats, mid_his, cat_his, mid_mask,
         target, sl, noclk_mids, noclk_cats) = out

        total_batches += 1
        # 속도 측정: forward 영역만 타이밍
        if measure_speed and not dev_str_printed:
            print(f"[speed] device: {_device_summary()}")
            print(f"[speed] warmup_batches={warmup_batches}")
            dev_str_printed = True

        t0 = time.time()
        prob, loss, acc, aux_loss = model.calculate(
            sess, [uids, mids, cats, mid_his, cat_his, mid_mask, target, sl, noclk_mids, noclk_cats]
        )
        t1 = time.time()

        if measure_speed and total_batches > warmup_batches:
            dt = t1 - t0
            total_fwd_time_s += dt
            batch_times_ms.append(dt * 1000.0)
            measured_batches += 1
            measured_samples += len(uids)

        nums += 1
        loss_sum += loss
        accuracy_sum += acc
        aux_loss_sum += aux_loss

        # AUC 계산용 저장
        prob_1 = prob[:, 0].tolist()
        target_1 = target[:, 0].tolist()
        for p, t in zip(prob_1, target_1):
            stored_arr.append([p, t])

    if nums == 0:
        # 빈 데이터셋
        if measure_speed:
            print("[speed] no data to measure.")
        return 0.0, 0.0, 0.0, 0.0

    test_auc = calc_auc(stored_arr)
    accuracy_sum = accuracy_sum / nums
    loss_sum = loss_sum / nums
    aux_loss_sum = aux_loss_sum / nums

    global best_auc
    if best_auc < test_auc:
        best_auc = test_auc
        _ensure_dir(model_path)
        model.save(sess, model_path)

    # 속도 측정 요약 출력
    if measure_speed:
        if measured_batches > 0 and total_fwd_time_s > 0:
            fps = measured_samples / total_fwd_time_s
            avg_batch_ms = float(numpy.mean(batch_times_ms))
            p50 = float(numpy.percentile(batch_times_ms, 50))
            p90 = float(numpy.percentile(batch_times_ms, 90))
            p95 = float(numpy.percentile(batch_times_ms, 95))
            per_sample_ms = 1000.0 / fps
            print(
                f"[speed][{speed_tag}] batches_measured={measured_batches}, "
                f"samples={measured_samples}, total_fwd_time={total_fwd_time_s:.3f}s\n"
                f"  - FPS (samples/sec): {fps:.2f}\n"
                f"  - Avg batch time: {avg_batch_ms:.2f} ms "
                f"(p50={p50:.2f} ms, p90={p90:.2f} ms, p95={p95:.2f} ms)\n"
                f"  - Avg latency per sample: {per_sample_ms:.3f} ms"
            )
        else:
            print(f"[speed][{speed_tag}] Not enough batches after warmup to measure.")

    return test_auc, loss_sum, accuracy_sum, aux_loss_sum


def _make_sess_config():
    """Build tf.ConfigProto honoring env controls for device & threads."""
    device = os.getenv('BENCH_DEVICE', 'auto').lower()
    intra = int(os.getenv('TF_NUM_INTRAOP_THREADS', '0') or 0)
    inter = int(os.getenv('TF_NUM_INTEROP_THREADS', '0') or 0)

    gpu_opts = tf.GPUOptions(allow_growth=True)
    cfg = tf.ConfigProto(gpu_options=gpu_opts, allow_soft_placement=True)

    # 스레드 고정(0이면 TF 기본 유지)
    if intra > 0:
        cfg.intra_op_parallelism_threads = intra
    if inter > 0:
        cfg.inter_op_parallelism_threads = inter

    # 디바이스 선택
    if device == 'cpu':
        cfg.device_count['GPU'] = 0
    elif device == 'gpu':
        # GPU가 보이면 TF가 자동 할당. 설정은 allow_soft_placement로 충분.
        pass
    else:
        # auto
        pass
    return cfg


def train(
    train_file="local_train_splitByUser",
    test_file="local_test_splitByUser",
    uid_voc="uid_voc.pkl",
    mid_voc="mid_voc.pkl",
    cat_voc="cat_voc.pkl",
    batch_size=128,
    maxlen=100,
    test_iter=100,
    save_iter=100,
    model_type='DNN',
    seed=2,
):
    model_path = "dnn_save_path/ckpt_noshuff" + model_type + str(seed)
    best_model_path = "dnn_best_model/ckpt_noshuff" + model_type + str(seed)
    _ensure_dir(model_path)
    _ensure_dir(best_model_path)

    with tf.Session(config=_make_sess_config()) as sess:
        train_data = DataIterator(train_file, uid_voc, mid_voc, cat_voc, batch_size, maxlen, shuffle_each_epoch=False)
        test_data = DataIterator(test_file, uid_voc, mid_voc, cat_voc, batch_size, maxlen)
        n_uid, n_mid, n_cat = train_data.get_n()

        if model_type == 'DNN':
            model = Model_DNN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'PNN':
            model = Model_PNN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'Wide':
            model = Model_WideDeep(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'DIN':
            model = Model_DIN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'DIN-V2-gru-att-gru':
            model = Model_DIN_V2_Gru_att_Gru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'DIN-V2-gru-gru-att':
            model = Model_DIN_V2_Gru_Gru_att(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'DIN-V2-gru-qa-attGru':
            model = Model_DIN_V2_Gru_QA_attGru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'DIN-V2-gru-vec-attGru':
            model = Model_DIN_V2_Gru_Vec_attGru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'DIEN':
            model = Model_DIN_V2_Gru_Vec_attGru_Neg(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        else:
            print("Invalid model_type : %s" % model_type)
            return

        sess.run(tf.global_variables_initializer())
        sess.run(tf.local_variables_initializer())
        sys.stdout.flush()

        # 첫 평가(속도 측정 없이)
        auc0, loss0, acc0, aux0 = eval(sess, test_data, model, best_model_path,
                                       measure_speed=False)
        print('test(A0): test_auc: %.4f ---- test_loss: %.4f ---- test_accuracy: %.4f ---- test_aux_loss: %.4f'
              % (auc0, loss0, acc0, aux0))
        sys.stdout.flush()

        iter_cnt = 0
        lr = 0.001
        for epoch in range(3):
            loss_sum = 0.0
            accuracy_sum = 0.0
            aux_loss_sum = 0.0
            for src, tgt in train_data:
                (uids, mids, cats, mid_his, cat_his, mid_mask,
                 target, sl, noclk_mids, noclk_cats) = prepare_data(src, tgt, maxlen, return_neg=True)

                # 드문 케이스: 빈 배치면 스킵
                if uids is None:
                    continue

                loss, acc, aux_loss = model.train(
                    sess, [uids, mids, cats, mid_his, cat_his, mid_mask, target, sl, lr, noclk_mids, noclk_cats]
                )
                loss_sum += loss
                accuracy_sum += acc
                aux_loss_sum += aux_loss
                iter_cnt += 1

                if (iter_cnt % test_iter) == 0:
                    print('iter: %d ----> train_loss: %.4f ---- train_accuracy: %.4f ---- train_aux_loss: %.4f'
                          % (iter_cnt, loss_sum / test_iter, accuracy_sum / test_iter, aux_loss_sum / test_iter))
                    # 학습 중에는 속도 측정 오프로 유지(원하면 measure_speed=True로 변경 가능)
                    auc1, loss1, acc1, aux1 = eval(sess, test_data, model, best_model_path,
                                                   measure_speed=False)
                    print('          eval     ----> test_auc: %.4f ---- test_loss: %.4f ---- test_accuracy: %.4f ---- test_aux_loss: %.4f'
                          % (auc1, loss1, acc1, aux1))
                    loss_sum = 0.0
                    accuracy_sum = 0.0
                    aux_loss_sum = 0.0
                    sys.stdout.flush()

                if (iter_cnt % save_iter) == 0:
                    print('save model iter: %d' % iter_cnt)
                    _ensure_dir(model_path)
                    model.save(sess, model_path + "--" + str(iter_cnt))

            lr *= 0.5


def test(
    train_file="local_train_splitByUser",
    test_file="local_test_splitByUser",
    uid_voc="uid_voc.pkl",
    mid_voc="mid_voc.pkl",
    cat_voc="cat_voc.pkl",
    batch_size=128,
    maxlen=100,
    model_type='DNN',
    seed=2
):
    model_path = "dnn_best_model/ckpt_noshuff" + model_type + str(seed)

    with tf.Session(config=_make_sess_config()) as sess:
        train_data = DataIterator(train_file, uid_voc, mid_voc, cat_voc, batch_size, maxlen)
        test_data = DataIterator(test_file, uid_voc, mid_voc, cat_voc, batch_size, maxlen)
        n_uid, n_mid, n_cat = train_data.get_n()

        if model_type == 'DNN':
            model = Model_DNN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'PNN':
            model = Model_PNN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'Wide':
            model = Model_WideDeep(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'DIN':
            model = Model_DIN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'DIN-V2-gru-att-gru':
            model = Model_DIN_V2_Gru_att_Gru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'DIN-V2-gru-gru-att':
            model = Model_DIN_V2_Gru_Gru_att(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'DIN-V2-gru-qa-attGru':
            model = Model_DIN_V2_Gru_QA_attGru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'DIN-V2-gru-vec-attGru':
            model = Model_DIN_V2_Gru_Vec_attGru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        elif model_type == 'DIEN':
            model = Model_DIN_V2_Gru_Vec_attGru_Neg(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
        else:
            print("Invalid model_type : %s" % model_type)
            return

        # best 모델 로드 후 평가(+속도 측정, 반복)
        model.restore(sess, model_path)

        warmup = int(os.getenv('BENCH_WARMUP', '50'))
        repeat = int(os.getenv('BENCH_REPEAT', '3'))

        auc_list, loss_list, acc_list, aux_list = [], [], [], []
        for r in range(repeat):
            # 동일 순서 보장 (DataIterator에 reset이 있으면 사용)
            if hasattr(test_data, 'reset'):
                test_data.reset()
            auc, loss, acc, aux = eval(
                sess, test_data, model, model_path,
                measure_speed=True, warmup_batches=warmup, speed_tag=f"TEST-R{r+1}"
            )
            auc_list.append(auc); loss_list.append(loss); acc_list.append(acc); aux_list.append(aux)

        # 중앙값/평균(변동 줄여서 대표값)
        print("[summary] device:", os.getenv('BENCH_DEVICE', 'auto'))
        print("[summary] repeats:", repeat, "warmup:", warmup)
        print("  auc  median=%.4f  mean=%.4f" % (np.median(auc_list), np.mean(auc_list)))
        print("  loss median=%.4f  mean=%.4f" % (np.median(loss_list), np.mean(loss_list)))
        print("  acc  median=%.4f  mean=%.4f" % (np.median(acc_list), np.mean(acc_list)))
        print("  aux  median=%.4f  mean=%.4f" % (np.median(aux_list), np.mean(aux_list)))


def bench(
    model_type='DIEN',
    seed=2,
    train_file="local_train_splitByUser",
    test_file="local_test_splitByUser",
    uid_voc="uid_voc.pkl",
    mid_voc="mid_voc.pkl",
    cat_voc="cat_voc.pkl",
    batch_size=128,
    maxlen=100,
):
    """
    간단 벤치 모드:
      - CPU와 GPU(있을 때) 각각에서 test()를 반복 실행하여
        속도/정확도 지표를 비교한다.
      - 제어는 환경변수 BENCH_WARMUP, BENCH_REPEAT, 스레드 변수 등 사용.
    """
    original_device = os.getenv('BENCH_DEVICE', 'auto')

    devices = ['cpu']
    if _has_gpu():
        devices.append('gpu')

    print("===== BENCH START =====")
    print("devices to test:", devices)
    print("BENCH_WARMUP =", os.getenv('BENCH_WARMUP', '50'),
          "BENCH_REPEAT =", os.getenv('BENCH_REPEAT', '3'))
    print("TF_NUM_INTRAOP_THREADS =", os.getenv('TF_NUM_INTRAOP_THREADS', 'unset'),
          "TF_NUM_INTEROP_THREADS =", os.getenv('TF_NUM_INTEROP_THREADS', 'unset'),
          "OMP_NUM_THREADS =", os.getenv('OMP_NUM_THREADS', 'unset'))
    print("=======================")

    for dev in devices:
        print("\n--- [bench] device =", dev, " ---")
        os.environ['BENCH_DEVICE'] = dev
        # 동일 스크립트 내에서 test() 호출
        test(
            train_file=train_file,
            test_file=test_file,
            uid_voc=uid_voc,
            mid_voc=mid_voc,
            cat_voc=cat_voc,
            batch_size=batch_size,
            maxlen=maxlen,
            model_type=model_type,
            seed=seed
        )

    # 복원
    os.environ['BENCH_DEVICE'] = original_device
    print("\n===== BENCH END =====")


if __name__ == '__main__':
    if len(sys.argv) == 4:
        SEED = int(sys.argv[3])
    else:
        SEED = 3

    # 시드 고정 (TF2 호환)
    if _tf.__version__.startswith('2'):
        tf.set_random_seed(SEED)
    else:
        tf.set_random_seed(SEED)

    numpy.random.seed(SEED)
    random.seed(SEED)

    # CLI:
    #   python train_tf2.py train DIEN [seed]
    #   python train_tf2.py test  DIEN [seed]
    #   python train_tf2.py bench DIEN [seed]
    if len(sys.argv) >= 3 and sys.argv[1] == 'train':
        train(model_type=sys.argv[2], seed=SEED)
    elif len(sys.argv) >= 3 and sys.argv[1] == 'test':
        test(model_type=sys.argv[2], seed=SEED)
    elif len(sys.argv) >= 3 and sys.argv[1] == 'bench':
        bench(model_type=sys.argv[2], seed=SEED)
    else:
        print('Usage:')
        print('  python train_tf2.py train DIEN [seed]')
        print('  python train_tf2.py test  DIEN [seed]')
        print('  python train_tf2.py bench DIEN [seed]')
