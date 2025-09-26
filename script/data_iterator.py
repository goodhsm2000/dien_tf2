import numpy
import json
# import cPickle as pkl
import _pickle as pkl
import random
import gzip

import shuffle

# ---------- Py3-friendly helpers ----------

def _to_str_keys(d):
    """Ensure dict keys are str (not bytes)."""
    return {str(k): v for (k, v) in d.items()}

def load_dict(filename):
    """
    Load vocabulary dicts saved as JSON or pickle.
    - JSON은 텍스트 모드로 UTF-8 읽기
    - pickle은 Py2 호환(encoding='latin1' 시도)
    - 반환 dict의 키는 모두 str로 통일
    """
    # 먼저 JSON 시도
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            return _to_str_keys(obj)
        return obj
    except Exception:
        # pickle로 fallback
        with open(filename, 'rb') as f:
            try:
                obj = pkl.load(f, encoding='latin1')  # Py2→Py3 호환
            except TypeError:
                obj = pkl.load(f)
        if isinstance(obj, dict):
            return _to_str_keys(obj)
        return obj


def fopen(filename, mode='r'):
    """
    텍스트 파일/압축파일을 파이썬3 방식으로 엶.
    - .gz 텍스트: 'rt', 바이너리: 'rb'
    - 일반 텍스트: UTF-8 인코딩
    """
    if filename.endswith('.gz'):
        if 'b' in mode:
            return gzip.open(filename, mode)
        else:
            return gzip.open(filename, mode + 't')
    # 일반 파일
    if 'b' in mode:
        return open(filename, mode)
    else:
        return open(filename, mode, encoding='utf-8')


class DataIterator:
    def __init__(self, source,
                 uid_voc,
                 mid_voc,
                 cat_voc,
                 batch_size=128,
                 maxlen=100,
                 skip_empty=False,
                 shuffle_each_epoch=False,
                 sort_by_length=True,
                 max_batch_size=20,
                 minlen=None):

        # 데이터 소스 준비
        if shuffle_each_epoch:
            self.source_orig = source
            self.source = shuffle.main(self.source_orig, temporary=True)
        else:
            self.source = fopen(source, 'r')

        # 사전 로딩 (키는 str로 통일)
        self.source_dicts = []
        for source_dict in [uid_voc, mid_voc, cat_voc]:
            self.source_dicts.append(load_dict(source_dict))

        # item→category 매핑 구성
        with open("item-info", "r", encoding='utf-8') as f_meta:
            meta_map = {}
            for line in f_meta:
                arr = line.strip().split("\t")
                if arr[0] not in meta_map:
                    meta_map[arr[0]] = arr[1]

        self.meta_id_map = {}
        # 기본값(unk) 매핑
        self.meta_id_map[0] = 0

        for key in meta_map:
            val = meta_map[key]
            if key in self.source_dicts[1]:
                mid_idx = self.source_dicts[1][key]
            else:
                mid_idx = 0
            if val in self.source_dicts[2]:
                cat_idx = self.source_dicts[2][val]
            else:
                cat_idx = 0
            self.meta_id_map[mid_idx] = cat_idx

        # 리뷰 파일에서 미노출 샘플링용 mid 목록 구성
        self.mid_list_for_random = []
        with open("reviews-info", "r", encoding='utf-8') as f_review:
            for line in f_review:
                arr = line.strip().split("\t")
                tmp_idx = 0
                if len(arr) > 1 and arr[1] in self.source_dicts[1]:
                    tmp_idx = self.source_dicts[1][arr[1]]
                self.mid_list_for_random.append(tmp_idx)

        # 하이퍼파라미터/상태
        self.batch_size = batch_size
        self.maxlen = maxlen
        self.minlen = minlen
        self.skip_empty = skip_empty

        self.n_uid = len(self.source_dicts[0])
        self.n_mid = len(self.source_dicts[1])
        self.n_cat = len(self.source_dicts[2])

        self.shuffle = shuffle_each_epoch
        self.sort_by_length = sort_by_length

        self.source_buffer = []
        self.k = batch_size * max_batch_size

        self.end_of_data = False

    def get_n(self):
        return self.n_uid, self.n_mid, self.n_cat

    # ---------- Py3 Iterator protocol ----------
    def __iter__(self):
        # 필요시 에폭마다 리셋하려면 여기에 self.reset()을 넣어도 됨
        return self

    def __next__(self):
        return self.next()

    # ---------- Original helpers ----------
    def reset(self):
        if self.shuffle:
            self.source = shuffle.main(self.source_orig, temporary=True)
        else:
            # 텍스트 파일 포인터를 처음으로
            try:
                self.source.seek(0)
            except Exception:
                # 혹시 파일이 아닌 스트림이면 무시
                pass

    def next(self):
        if self.end_of_data:
            self.end_of_data = False
            self.reset()
            raise StopIteration

        source = []
        target = []

        if len(self.source_buffer) == 0:
            for _ in range(self.k):  # xrange -> range
                ss = self.source.readline()
                if ss == "":
                    break
                self.source_buffer.append(ss.strip("\n").split("\t"))

            # 히스토리 길이로 정렬
            if self.sort_by_length:
                his_length = numpy.array([len(s[4].split("")) for s in self.source_buffer])
                tidx = his_length.argsort()
                _sbuf = [self.source_buffer[i] for i in tidx]
                self.source_buffer = _sbuf
            else:
                self.source_buffer.reverse()

        if len(self.source_buffer) == 0:
            self.end_of_data = False
            self.reset()
            raise StopIteration

        try:
            # 실제 배치 생성
            while True:
                try:
                    ss = self.source_buffer.pop()
                except IndexError:
                    break

                # 필드: [label, uid, mid, cat, mid_hist_seq, cat_hist_seq, ...]
                uid = self.source_dicts[0][ss[1]] if ss[1] in self.source_dicts[0] else 0
                mid = self.source_dicts[1][ss[2]] if ss[2] in self.source_dicts[1] else 0
                cat = self.source_dicts[2][ss[3]] if ss[3] in self.source_dicts[2] else 0

                tmp = []
                for fea in ss[4].split(""):
                    m = self.source_dicts[1][fea] if fea in self.source_dicts[1] else 0
                    tmp.append(m)
                mid_list = tmp

                tmp1 = []
                for fea in ss[5].split(""):
                    c = self.source_dicts[2][fea] if fea in self.source_dicts[2] else 0
                    tmp1.append(c)
                cat_list = tmp1

                # 길이/빈 시퀀스 필터링
                if self.minlen is not None:
                    if len(mid_list) <= self.minlen:
                        continue
                if self.skip_empty and (not mid_list):
                    continue

                # negative sampling (미클릭)
                noclk_mid_list = []
                noclk_cat_list = []
                for pos_mid in mid_list:
                    noclk_tmp_mid = []
                    noclk_tmp_cat = []
                    noclk_index = 0
                    while True:
                        if not self.mid_list_for_random:
                            break
                        noclk_mid_indx = random.randint(0, len(self.mid_list_for_random) - 1)
                        noclk_mid = self.mid_list_for_random[noclk_mid_indx]
                        if noclk_mid == pos_mid:
                            continue
                        noclk_tmp_mid.append(noclk_mid)
                        # KeyError 방지: 없는 mid는 0으로
                        noclk_tmp_cat.append(self.meta_id_map.get(noclk_mid, 0))
                        noclk_index += 1
                        if noclk_index >= 5:
                            break
                    noclk_mid_list.append(noclk_tmp_mid)
                    noclk_cat_list.append(noclk_tmp_cat)

                source.append([uid, mid, cat, mid_list, cat_list, noclk_mid_list, noclk_cat_list])
                target.append([float(ss[0]), 1 - float(ss[0])])

                if len(source) >= self.batch_size or len(target) >= self.batch_size:
                    break

        except IOError:
            self.end_of_data = True

        # 모두 필터링된 경우 다음 배치 시도(없으면 StopIteration)
        if len(source) == 0 or len(target) == 0:
            return self.next()

        return source, target
