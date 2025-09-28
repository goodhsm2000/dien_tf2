# # -*- coding: utf-8 -*-
# import os
# import sys
# import time
# import random
# import numpy
# from data_iterator import DataIterator
# from model import *
# from utils import *

# # --- TensorFlow 2.x 호환: TF1 세션/그래프 API 사용 ---
# import tensorflow as _tf
# if _tf.__version__.startswith('2'):
#     import tensorflow.compat.v1 as tf
#     tf.disable_eager_execution()
# else:
#     tf = _tf
# # -----------------------------------------------------

# EMBEDDING_DIM = 18
# HIDDEN_SIZE = 18 * 2
# ATTENTION_SIZE = 18 * 2
# best_auc = 0.0


# def _ensure_dir(path):
#     """모델 저장할 디렉토리가 없으면 생성."""
#     d = os.path.dirname(path)
#     if d and not os.path.exists(d):
#         os.makedirs(d, exist_ok=True)


# def _device_summary():
#     """사용 중인 디바이스 요약 문자열(GPU 있으면 GPU, 없으면 CPU)."""
#     try:
#         gpus = _tf.config.list_physical_devices('GPU')
#     except Exception:
#         gpus = []
#     if gpus:
#         names = []
#         for i, gpu in enumerate(gpus):
#             # gpu.name 예: '/physical_device:GPU:0'
#             names.append(getattr(gpu, 'name', f'GPU:{i}'))
#         return f"GPU (count={len(gpus)}): " + ", ".join(names)
#     return "CPU (no visible GPU)"


# def prepare_data(input, target, maxlen=None, return_neg=False):
#     """
#     입력 포맷 가정:
#       input[i] = [uid, mid, cat, seq_mid, seq_cat, neg_seq_mid, neg_seq_cat]
#     """
#     lengths_x = [len(inp[3]) for inp in input]
#     seqs_mid = [inp[3] for inp in input]
#     seqs_cat = [inp[4] for inp in input]
#     noclk_seqs_mid = [inp[5] for inp in input]
#     noclk_seqs_cat = [inp[6] for inp in input]

#     if maxlen is not None:
#         new_seqs_mid, new_seqs_cat = [], []
#         new_noclk_seqs_mid, new_noclk_seqs_cat = [], []
#         new_lengths_x = []
#         for l_x, inp in zip(lengths_x, input):
#             if l_x > maxlen:
#                 start = l_x - maxlen
#                 new_seqs_mid.append(inp[3][start:])
#                 new_seqs_cat.append(inp[4][start:])
#                 new_noclk_seqs_mid.append(inp[5][start:])
#                 new_noclk_seqs_cat.append(inp[6][start:])
#                 new_lengths_x.append(maxlen)
#             else:
#                 new_seqs_mid.append(inp[3])
#                 new_seqs_cat.append(inp[4])
#                 new_noclk_seqs_mid.append(inp[5])
#                 new_noclk_seqs_cat.append(inp[6])
#                 new_lengths_x.append(l_x)
#         lengths_x = new_lengths_x
#         seqs_mid = new_seqs_mid
#         seqs_cat = new_seqs_cat
#         noclk_seqs_mid = new_noclk_seqs_mid
#         noclk_seqs_cat = new_noclk_seqs_cat

#     # 빈 배치 방어: 호출부 언패킹 수에 맞춰 None 튜플 반환
#     if len(lengths_x) < 1:
#         return (None,) * (10 if return_neg else 8)

#     n_samples = len(seqs_mid)
#     maxlen_x = numpy.max(lengths_x)
#     # 부정 샘플 수 추정 (neg 시퀀스: [L, neg_k])
#     if noclk_seqs_mid and len(noclk_seqs_mid[0]) > 0:
#         neg_samples = len(noclk_seqs_mid[0][0])
#     else:
#         neg_samples = 0

#     mid_his = numpy.zeros((n_samples, maxlen_x), dtype='int64')
#     cat_his = numpy.zeros((n_samples, maxlen_x), dtype='int64')
#     mid_mask = numpy.zeros((n_samples, maxlen_x), dtype='float32')

#     if neg_samples > 0:
#         noclk_mid_his = numpy.zeros((n_samples, maxlen_x, neg_samples), dtype='int64')
#         noclk_cat_his = numpy.zeros((n_samples, maxlen_x, neg_samples), dtype='int64')
#     else:
#         noclk_mid_his = None
#         noclk_cat_his = None

#     for idx, (s_x, s_y, no_sx, no_sy) in enumerate(zip(seqs_mid, seqs_cat, noclk_seqs_mid, noclk_seqs_cat)):
#         L = lengths_x[idx]
#         mid_mask[idx, :L] = 1.0
#         mid_his[idx, :L] = s_x
#         cat_his[idx, :L] = s_y
#         if neg_samples > 0:
#             noclk_mid_his[idx, :L, :] = no_sx
#             noclk_cat_his[idx, :L, :] = no_sy

#     uids = numpy.array([inp[0] for inp in input])
#     mids = numpy.array([inp[1] for inp in input])
#     cats = numpy.array([inp[2] for inp in input])

#     if return_neg:
#         return (
#             uids, mids, cats, mid_his, cat_his, mid_mask,
#             numpy.array(target), numpy.array(lengths_x),
#             noclk_mid_his, noclk_cat_his
#         )
#     else:
#         return (
#             uids, mids, cats, mid_his, cat_his, mid_mask,
#             numpy.array(target), numpy.array(lengths_x)
#         )


# def eval(sess, test_data, model, model_path,
#          measure_speed=False, warmup_batches=0, speed_tag="TEST"):
#     """
#     평가 + (옵션) 속도 측정.
#     - measure_speed=True이면 모델 forward(session.run) 구간만 시간 측정.
#     - warmup_batches: 앞의 몇 배치는 속도 계산에서 제외(워밍업).
#     """
#     loss_sum = 0.0
#     accuracy_sum = 0.0
#     aux_loss_sum = 0.0
#     nums = 0
#     stored_arr = []

#     # 속도 측정용 변수
#     total_fwd_time_s = 0.0
#     batch_times_ms = []
#     measured_batches = 0
#     measured_samples = 0
#     total_batches = 0
#     dev_str_printed = False

#     for src, tgt in test_data:
#         out = prepare_data(src, tgt, return_neg=True)
#         if out[0] is None:  # 빈 배치 방어
#             continue
#         (uids, mids, cats, mid_his, cat_his, mid_mask,
#          target, sl, noclk_mids, noclk_cats) = out

#         total_batches += 1
#         # 속도 측정: forward 영역만 타이밍
#         if measure_speed and not dev_str_printed:
#             print(f"[speed] device: {_device_summary()}")
#             print(f"[speed] warmup_batches={warmup_batches}")
#             dev_str_printed = True

#         t0 = time.time()
#         prob, loss, acc, aux_loss = model.calculate(
#             sess, [uids, mids, cats, mid_his, cat_his, mid_mask, target, sl, noclk_mids, noclk_cats]
#         )
#         t1 = time.time()

#         if measure_speed and total_batches > warmup_batches:
#             dt = t1 - t0
#             total_fwd_time_s += dt
#             batch_times_ms.append(dt * 1000.0)
#             measured_batches += 1
#             measured_samples += len(uids)

#         nums += 1
#         loss_sum += loss
#         accuracy_sum += acc
#         aux_loss_sum += aux_loss

#         # AUC 계산용 저장
#         prob_1 = prob[:, 0].tolist()
#         target_1 = target[:, 0].tolist()
#         for p, t in zip(prob_1, target_1):
#             stored_arr.append([p, t])

#     if nums == 0:
#         # 빈 데이터셋
#         if measure_speed:
#             print("[speed] no data to measure.")
#         return 0.0, 0.0, 0.0, 0.0

#     test_auc = calc_auc(stored_arr)
#     accuracy_sum = accuracy_sum / nums
#     loss_sum = loss_sum / nums
#     aux_loss_sum = aux_loss_sum / nums

#     global best_auc
#     if best_auc < test_auc:
#         best_auc = test_auc
#         _ensure_dir(model_path)
#         model.save(sess, model_path)

#     # 속도 측정 요약 출력
#     if measure_speed:
#         if measured_batches > 0 and total_fwd_time_s > 0:
#             fps = measured_samples / total_fwd_time_s
#             avg_batch_ms = float(numpy.mean(batch_times_ms))
#             p50 = float(numpy.percentile(batch_times_ms, 50))
#             p90 = float(numpy.percentile(batch_times_ms, 90))
#             p95 = float(numpy.percentile(batch_times_ms, 95))
#             per_sample_ms = 1000.0 / fps
#             print(
#                 f"[speed][{speed_tag}] batches_measured={measured_batches}, "
#                 f"samples={measured_samples}, total_fwd_time={total_fwd_time_s:.3f}s\n"
#                 f"  - FPS (samples/sec): {fps:.2f}\n"
#                 f"  - Avg batch time: {avg_batch_ms:.2f} ms "
#                 f"(p50={p50:.2f} ms, p90={p90:.2f} ms, p95={p95:.2f} ms)\n"
#                 f"  - Avg latency per sample: {per_sample_ms:.3f} ms"
#             )
#         else:
#             print(f"[speed][{speed_tag}] Not enough batches after warmup to measure.")

#     return test_auc, loss_sum, accuracy_sum, aux_loss_sum


# def train(
#     train_file="local_train_splitByUser",
#     test_file="local_test_splitByUser",
#     uid_voc="uid_voc.pkl",
#     mid_voc="mid_voc.pkl",
#     cat_voc="cat_voc.pkl",
#     batch_size=128,
#     maxlen=100,
#     test_iter=100,
#     save_iter=100,
#     model_type='DNN',
#     seed=2,
# ):
#     model_path = "dnn_save_path/ckpt_noshuff" + model_type + str(seed)
#     best_model_path = "dnn_best_model/ckpt_noshuff" + model_type + str(seed)
#     _ensure_dir(model_path)
#     _ensure_dir(best_model_path)

#     gpu_options = tf.GPUOptions(allow_growth=True)
#     with tf.Session(config=tf.ConfigProto(gpu_options=gpu_options)) as sess:
#         train_data = DataIterator(train_file, uid_voc, mid_voc, cat_voc, batch_size, maxlen, shuffle_each_epoch=False)
#         test_data = DataIterator(test_file, uid_voc, mid_voc, cat_voc, batch_size, maxlen)
#         n_uid, n_mid, n_cat = train_data.get_n()

#         if model_type == 'DNN':
#             model = Model_DNN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'PNN':
#             model = Model_PNN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'Wide':
#             model = Model_WideDeep(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'DIN':
#             model = Model_DIN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'DIN-V2-gru-att-gru':
#             model = Model_DIN_V2_Gru_att_Gru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'DIN-V2-gru-gru-att':
#             model = Model_DIN_V2_Gru_Gru_att(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'DIN-V2-gru-qa-attGru':
#             model = Model_DIN_V2_Gru_QA_attGru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'DIN-V2-gru-vec-attGru':
#             model = Model_DIN_V2_Gru_Vec_attGru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'DIEN':
#             model = Model_DIN_V2_Gru_Vec_attGru_Neg(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         else:
#             print("Invalid model_type : %s" % model_type)
#             return

#         sess.run(tf.global_variables_initializer())
#         sess.run(tf.local_variables_initializer())
#         sys.stdout.flush()

#         # 첫 평가(속도 측정 없이)
#         auc0, loss0, acc0, aux0 = eval(sess, test_data, model, best_model_path,
#                                        measure_speed=False)
#         print('test(A0): test_auc: %.4f ---- test_loss: %.4f ---- test_accuracy: %.4f ---- test_aux_loss: %.4f'
#               % (auc0, loss0, acc0, aux0))
#         sys.stdout.flush()

#         iter_cnt = 0
#         lr = 0.001
#         for epoch in range(3):
#             loss_sum = 0.0
#             accuracy_sum = 0.0
#             aux_loss_sum = 0.0
#             for src, tgt in train_data:
#                 (uids, mids, cats, mid_his, cat_his, mid_mask,
#                  target, sl, noclk_mids, noclk_cats) = prepare_data(src, tgt, maxlen, return_neg=True)

#                 # 드문 케이스: 빈 배치면 스킵
#                 if uids is None:
#                     continue

#                 loss, acc, aux_loss = model.train(
#                     sess, [uids, mids, cats, mid_his, cat_his, mid_mask, target, sl, lr, noclk_mids, noclk_cats]
#                 )
#                 loss_sum += loss
#                 accuracy_sum += acc
#                 aux_loss_sum += aux_loss
#                 iter_cnt += 1

#                 if (iter_cnt % test_iter) == 0:
#                     print('iter: %d ----> train_loss: %.4f ---- train_accuracy: %.4f ---- train_aux_loss: %.4f'
#                           % (iter_cnt, loss_sum / test_iter, accuracy_sum / test_iter, aux_loss_sum / test_iter))
#                     # 학습 중에는 속도 측정 오프로 유지(원하면 measure_speed=True로 변경 가능)
#                     auc1, loss1, acc1, aux1 = eval(sess, test_data, model, best_model_path,
#                                                    measure_speed=False)
#                     print('          eval     ----> test_auc: %.4f ---- test_loss: %.4f ---- test_accuracy: %.4f ---- test_aux_loss: %.4f'
#                           % (auc1, loss1, acc1, aux1))
#                     loss_sum = 0.0
#                     accuracy_sum = 0.0
#                     aux_loss_sum = 0.0
#                     sys.stdout.flush()

#                 if (iter_cnt % save_iter) == 0:
#                     print('save model iter: %d' % iter_cnt)
#                     _ensure_dir(model_path)
#                     model.save(sess, model_path + "--" + str(iter_cnt))

#             lr *= 0.5


# def test(
#     train_file="local_train_splitByUser",
#     test_file="local_test_splitByUser",
#     uid_voc="uid_voc.pkl",
#     mid_voc="mid_voc.pkl",
#     cat_voc="cat_voc.pkl",
#     batch_size=128,
#     maxlen=100,
#     model_type='DNN',
#     seed=2
# ):
#     model_path = "dnn_best_model/ckpt_noshuff" + model_type + str(seed)
#     gpu_options = tf.GPUOptions(allow_growth=True)
#     with tf.Session(config=tf.ConfigProto(gpu_options=gpu_options)) as sess:
#         train_data = DataIterator(train_file, uid_voc, mid_voc, cat_voc, batch_size, maxlen)
#         test_data = DataIterator(test_file, uid_voc, mid_voc, cat_voc, batch_size, maxlen)
#         n_uid, n_mid, n_cat = train_data.get_n()

#         if model_type == 'DNN':
#             model = Model_DNN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'PNN':
#             model = Model_PNN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'Wide':
#             model = Model_WideDeep(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'DIN':
#             model = Model_DIN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'DIN-V2-gru-att-gru':
#             model = Model_DIN_V2_Gru_att_Gru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'DIN-V2-gru-gru-att':
#             model = Model_DIN_V2_Gru_Gru_att(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'DIN-V2-gru-qa-attGru':
#             model = Model_DIN_V2_Gru_QA_attGru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'DIN-V2-gru-vec-attGru':
#             model = Model_DIN_V2_Gru_Vec_attGru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         elif model_type == 'DIEN':
#             model = Model_DIN_V2_Gru_Vec_attGru_Neg(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
#         else:
#             print("Invalid model_type : %s" % model_type)
#             return

#         # best 모델 로드 후 평가(+속도 측정)
#         model.restore(sess, model_path)
#         # 테스트에서는 전체 배치에 대해 측정하도록 warmup_batches=0 권장
#         auc, loss, acc, aux = eval(sess, test_data, model, model_path,
#                                    measure_speed=True, warmup_batches=0, speed_tag="TEST")
#         print('test_auc: %.4f ---- test_loss: %.4f ---- test_accuracy: %.4f ---- test_aux_loss: %.4f'
#               % (auc, loss, acc, aux))


# if __name__ == '__main__':
#     if len(sys.argv) == 4:
#         SEED = int(sys.argv[3])
#     else:
#         SEED = 3

#     # 시드 고정 (TF2 호환)
#     if _tf.__version__.startswith('2'):
#         # compat.v1의 set_random_seed 사용
#         tf.set_random_seed(SEED)
#     else:
#         tf.set_random_seed(SEED)

#     numpy.random.seed(SEED)
#     random.seed(SEED)

#     if len(sys.argv) >= 3 and sys.argv[1] == 'train':
#         train(model_type=sys.argv[2], seed=SEED)
#     elif len(sys.argv) >= 3 and sys.argv[1] == 'test':
#         test(model_type=sys.argv[2], seed=SEED)
#     else:
#         print('Usage:')
#         print('  python train_tf2.py train DIEN [seed]')
#         print('  python train_tf2.py test DIEN  [seed]')

# -*- coding: utf-8 -*-
import os
import sys
import time
import random
import numpy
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


def _parse_flag(name, default=None):
    """--name=value 형태 간단 파서"""
    prefix = f"--{name}="
    for arg in sys.argv[1:]:
        if arg.startswith(prefix):
            return arg[len(prefix):]
    return default


def _parse_int_list_flag(name, default_csv):
    val = _parse_flag(name, default_csv)
    if val is None or val == "":
        return []
    return [int(x.strip()) for x in val.split(",") if x.strip()]


def prepare_data(input, target, maxlen=None, return_neg=False):
    """
    입력 포맷 가정:
      input[i] = [uid, mid, cat, seq_mid, seq_cat, neg_seq_mid, neg_seq_cat]
    """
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

    # 빈 배치 방어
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
         measure_speed=False, warmup_batches=0, speed_tag="TEST",
         max_measure_batches=None):
    """
    평가 + (옵션) 속도 측정.
    - measure_speed=True이면 모델 forward(session.run) 구간만 시간 측정.
    - warmup_batches: 앞의 몇 배치는 속도 계산에서 제외(워밍업).
    - max_measure_batches: 측정에 포함할 배치 수 상한(None이면 전체).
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

        if measure_speed and not dev_str_printed:
            print(f"[speed] device: {_device_summary()}")
            print(f"[speed] warmup_batches={warmup_batches}, max_measure_batches={max_measure_batches}")
            dev_str_printed = True

        t0 = time.time()
        prob, loss, acc, aux_loss = model.calculate(
            sess, [uids, mids, cats, mid_his, cat_his, mid_mask, target, sl, noclk_mids, noclk_cats]
        )
        t1 = time.time()

        if measure_speed and total_batches > warmup_batches:
            if (max_measure_batches is None) or (measured_batches < max_measure_batches):
                dt = t1 - t0
                total_fwd_time_s += dt
                batch_times_ms.append(dt * 1000.0)
                measured_batches += 1
                measured_samples += len(uids)
            # 측정 상한 도달 시 조기 종료
            if (max_measure_batches is not None) and (measured_batches >= max_measure_batches):
                pass  # loop 계속 돌아도 아래 요약에서 measured_batches 기준으로만 집계
        nums += 1
        loss_sum += loss
        accuracy_sum += acc
        aux_loss_sum += aux_loss

        # AUC 계산용 저장
        prob_1 = prob[:, 0].tolist()
        target_1 = target[:, 0].tolist()
        for p, t in zip(prob_1, target_1):
            stored_arr.append([p, t])

        # 측정 상한 도달 시 루프 종료
        if measure_speed and (max_measure_batches is not None) and (measured_batches >= max_measure_batches):
            break

    if nums == 0:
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
            print(f"[speed][{speed_tag}] Not enough measured batches after warmup.")

    return test_auc, loss_sum, accuracy_sum, aux_loss_sum


def _build_model(n_uid, n_mid, n_cat, model_type):
    if model_type == 'DNN':
        return Model_DNN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
    elif model_type == 'PNN':
        return Model_PNN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
    elif model_type == 'Wide':
        return Model_WideDeep(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
    elif model_type == 'DIN':
        return Model_DIN(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
    elif model_type == 'DIN-V2-gru-att-gru':
        return Model_DIN_V2_Gru_att_Gru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
    elif model_type == 'DIN-V2-gru-gru-att':
        return Model_DIN_V2_Gru_Gru_att(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
    elif model_type == 'DIN-V2-gru-qa-attGru':
        return Model_DIN_V2_Gru_QA_attGru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
    elif model_type == 'DIN-V2-gru-vec-attGru':
        return Model_DIN_V2_Gru_Vec_attGru(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
    elif model_type == 'DIEN':
        return Model_DIN_V2_Gru_Vec_attGru_Neg(n_uid, n_mid, n_cat, EMBEDDING_DIM, HIDDEN_SIZE, ATTENTION_SIZE)
    else:
        raise ValueError("Invalid model_type : %s" % model_type)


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
    device_mode='auto',   # 'auto' | 'cpu' | 'gpu'
    intra_threads=None,   # 선택적: CPU 튜닝
    inter_threads=None,   # 선택적: CPU 튜닝
):
    model_path = "dnn_save_path/ckpt_noshuff" + model_type + str(seed)
    best_model_path = "dnn_best_model/ckpt_noshuff" + model_type + str(seed)
    _ensure_dir(model_path)
    _ensure_dir(best_model_path)

    # 세션 구성
    config = tf.ConfigProto()
    if device_mode == 'cpu':
        config.device_count['GPU'] = 0
    config.gpu_options.allow_growth = True
    if intra_threads is not None:
        config.intra_op_parallelism_threads = int(intra_threads)
    if inter_threads is not None:
        config.inter_op_parallelism_threads = int(inter_threads)

    with tf.Session(config=config) as sess:
        train_data = DataIterator(train_file, uid_voc, mid_voc, cat_voc,
                                  batch_size, maxlen, shuffle_each_epoch=False)
        test_data = DataIterator(test_file, uid_voc, mid_voc, cat_voc,
                                 batch_size, maxlen, shuffle_each_epoch=False)
        n_uid, n_mid, n_cat = train_data.get_n()

        model = _build_model(n_uid, n_mid, n_cat, model_type)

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
    seed=2,
    device_mode='auto',   # 'auto' | 'cpu' | 'gpu'
    intra_threads=None,
    inter_threads=None,
):
    model_path = "dnn_best_model/ckpt_noshuff" + model_type + str(seed)

    config = tf.ConfigProto()
    if device_mode == 'cpu':
        config.device_count['GPU'] = 0
    config.gpu_options.allow_growth = True
    if intra_threads is not None:
        config.intra_op_parallelism_threads = int(intra_threads)
    if inter_threads is not None:
        config.inter_op_parallelism_threads = int(inter_threads)

    with tf.Session(config=config) as sess:
        train_data = DataIterator(train_file, uid_voc, mid_voc, cat_voc,
                                  batch_size, maxlen, shuffle_each_epoch=False)
        test_data = DataIterator(test_file, uid_voc, mid_voc, cat_voc,
                                 batch_size, maxlen, shuffle_each_epoch=False)
        n_uid, n_mid, n_cat = train_data.get_n()

        model = _build_model(n_uid, n_mid, n_cat, model_type)

        # best 모델 로드 후 평가(+속도 측정)
        model.restore(sess, model_path)
        auc, loss, acc, aux = eval(sess, test_data, model, model_path,
                                   measure_speed=True, warmup_batches=0, speed_tag="TEST",
                                   max_measure_batches=None)
        print('test_auc: %.4f ---- test_loss: %.4f ---- test_accuracy: %.4f ---- test_aux_loss: %.4f'
              % (auc, loss, acc, aux))


def bench(
    test_file="local_test_splitByUser",
    uid_voc="uid_voc.pkl",
    mid_voc="mid_voc.pkl",
    cat_voc="cat_voc.pkl",
    model_type='DIEN',
    seed=3,
    device_mode='both',       # 'auto' | 'cpu' | 'gpu' | 'both'
    batch_sizes=(1, 16, 32),
    lens=(20, 60, 100),       # maxlen 스윕
    warmup_batches=100,
    measure_batches=1000,
    intra_threads=None,
    inter_threads=None,
):
    """
    CPU/GPU 성능 벤치마크 스윕:
    - device_mode='both'이면 CPU와 GPU를 차례로 측정
    - 각 (B, maxlen) 조합에 대해 워밍업/측정을 수행
    """
    model_path = "dnn_best_model/ckpt_noshuff" + model_type + str(seed)
    device_list = []
    if device_mode == 'both':
        device_list = ['cpu', 'gpu']
    else:
        device_list = [device_mode]

    for dev in device_list:
        # 세션 구성
        config = tf.ConfigProto()
        if dev == 'cpu':
            config.device_count['GPU'] = 0
        config.gpu_options.allow_growth = True
        if intra_threads is not None:
            config.intra_op_parallelism_threads = int(intra_threads)
        if inter_threads is not None:
            config.inter_op_parallelism_threads = int(inter_threads)

        print(f"\n===== [BENCH] device={dev} =====")
        with tf.Session(config=config) as sess:
            # iterator는 조합마다 새로 만들어서 항상 같은 순서로 읽게 함
            # (shuffle_each_epoch=False)
            # 모델 빌드 & 로드
            # vocab 크기를 얻기 위해 일단 기본 배치로 하나 만든 뒤 get_n 사용
            tmp_iter = DataIterator(test_file, uid_voc, mid_voc, cat_voc,
                                    batch_size=1, maxlen=max(lens), shuffle_each_epoch=False)
            n_uid, n_mid, n_cat = tmp_iter.get_n()
            del tmp_iter

            model = _build_model(n_uid, n_mid, n_cat, model_type)
            sess.run(tf.global_variables_initializer())
            sess.run(tf.local_variables_initializer())
            model.restore(sess, model_path)

            for B in batch_sizes:
                for L in lens:
                    # 각 조합마다 fresh iterator
                    test_data = DataIterator(test_file, uid_voc, mid_voc, cat_voc,
                                             batch_size=B, maxlen=L, shuffle_each_epoch=False)
                    tag = f"dev={dev}|B={B}|L={L}"
                    print(f"\n[sweep] {tag}")
                    # 속도만 의미있게 보기 위해 평가 지표는 덤으로 계산
                    eval(sess, test_data, model, model_path,
                         measure_speed=True,
                         warmup_batches=warmup_batches,
                         speed_tag=tag,
                         max_measure_batches=measure_batches)


if __name__ == '__main__':
    # seed
    if len(sys.argv) >= 4:
        SEED = int(sys.argv[3])
    else:
        SEED = 3

    if _tf.__version__.startswith('2'):
        tf.set_random_seed(SEED)
    else:
        tf.set_random_seed(SEED)
    numpy.random.seed(SEED)
    random.seed(SEED)

    # 공통 옵션 파싱
    device_mode = _parse_flag("device", "auto")  # auto | cpu | gpu | both(bench 전용)
    intra_threads = _parse_flag("intra_threads", None)
    inter_threads = _parse_flag("inter_threads", None)

    if len(sys.argv) >= 3 and sys.argv[1] == 'train':
        train(model_type=sys.argv[2], seed=SEED,
              device_mode=device_mode,
              intra_threads=intra_threads, inter_threads=inter_threads)
    elif len(sys.argv) >= 3 and sys.argv[1] == 'test':
        test(model_type=sys.argv[2], seed=SEED,
             device_mode=device_mode,
             intra_threads=intra_threads, inter_threads=inter_threads)
    elif len(sys.argv) >= 3 and sys.argv[1] == 'bench':
        # bench 전용 추가 플래그
        batch_sizes = _parse_int_list_flag("batch_sizes", "1,16,32")
        lens = _parse_int_list_flag("lens", "20,60,100")
        warmup_batches = int(_parse_flag("warmup_batches", "100"))
        measure_batches = int(_parse_flag("measure_batches", "1000"))

        bench(model_type=sys.argv[2], seed=SEED,
              device_mode=device_mode,
              batch_sizes=tuple(batch_sizes),
              lens=tuple(lens),
              warmup_batches=warmup_batches,
              measure_batches=measure_batches,
              intra_threads=intra_threads, inter_threads=inter_threads)
    else:
        print('Usage:')
        print('  python train_tf2.py train DIEN [seed] [--device=auto|cpu|gpu] [--intra_threads=N] [--inter_threads=M]')
        print('  python train_tf2.py test  DIEN [seed] [--device=auto|cpu|gpu]')
        print('  python train_tf2.py bench DIEN [seed] --device=auto|cpu|gpu|both '
              '--warmup_batches=100 --measure_batches=1000 --batch_sizes=1,16,32 --lens=20,60,100')
