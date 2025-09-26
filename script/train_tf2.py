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


def eval(sess, test_data, model, model_path):
    loss_sum = 0.0
    accuracy_sum = 0.0
    aux_loss_sum = 0.0
    nums = 0
    stored_arr = []

    for src, tgt in test_data:
        out = prepare_data(src, tgt, return_neg=True)
        if out[0] is None:  # 빈 배치 방어
            continue
        (uids, mids, cats, mid_his, cat_his, mid_mask,
         target, sl, noclk_mids, noclk_cats) = out

        prob, loss, acc, aux_loss = model.calculate(
            sess, [uids, mids, cats, mid_his, cat_his, mid_mask, target, sl, noclk_mids, noclk_cats]
        )
        nums += 1
        loss_sum += loss
        accuracy_sum += acc
        aux_loss_sum += aux_loss  # 누적이 맞음

        # prob/target은 [B,2] 또는 [B,1] 등 구현에 따라 다를 수 있음
        # 원 레포 기준 [B,2] 가정: 양성 확률(prob[:,0]) 사용
        prob_1 = prob[:, 0].tolist()
        target_1 = target[:, 0].tolist()
        for p, t in zip(prob_1, target_1):
            stored_arr.append([p, t])

    if nums == 0:
        return 0.0, 0.0, 0.0, 0.0

    test_auc = calc_auc(stored_arr)
    accuracy_sum = accuracy_sum / nums
    loss_sum = loss_sum / nums
    aux_loss_sum = aux_loss_sum / nums  # 대입 누락 수정

    global best_auc
    if best_auc < test_auc:
        best_auc = test_auc
        _ensure_dir(model_path)
        model.save(sess, model_path)

    return test_auc, loss_sum, accuracy_sum, aux_loss_sum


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

    gpu_options = tf.GPUOptions(allow_growth=True)
    with tf.Session(config=tf.ConfigProto(gpu_options=gpu_options)) as sess:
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

        auc0, loss0, acc0, aux0 = eval(sess, test_data, model, best_model_path)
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
                    auc1, loss1, acc1, aux1 = eval(sess, test_data, model, best_model_path)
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
    gpu_options = tf.GPUOptions(allow_growth=True)
    with tf.Session(config=tf.ConfigProto(gpu_options=gpu_options)) as sess:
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

        # best 모델 로드 후 평가
        model.restore(sess, model_path)
        auc, loss, acc, aux = eval(sess, test_data, model, model_path)
        print('test_auc: %.4f ---- test_loss: %.4f ---- test_accuracy: %.4f ---- test_aux_loss: %.4f'
              % (auc, loss, acc, aux))


if __name__ == '__main__':
    if len(sys.argv) == 4:
        SEED = int(sys.argv[3])
    else:
        SEED = 3

    # 시드 고정 (TF2 호환)
    if _tf.__version__.startswith('2'):
        # compat.v1의 set_random_seed 사용
        tf.set_random_seed(SEED)
    else:
        tf.set_random_seed(SEED)

    numpy.random.seed(SEED)
    random.seed(SEED)

    if len(sys.argv) >= 3 and sys.argv[1] == 'train':
        train(model_type=sys.argv[2], seed=SEED)
    elif len(sys.argv) >= 3 and sys.argv[1] == 'test':
        test(model_type=sys.argv[2], seed=SEED)
    else:
        print('Usage:')
        print('  python train.py train DIEN [seed]')
        print('  python train.py test DIEN  [seed]')
