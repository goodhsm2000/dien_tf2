import numpy as np
from collections import Counter
from data_iterator import DataIterator

def inspect_seq_lengths(split_file="local_test_splitByUser",
                        uid_voc="uid_voc.pkl",
                        mid_voc="mid_voc.pkl",
                        cat_voc="cat_voc.pkl",
                        batch_size=128,
                        maxlen=100):
    it = DataIterator(split_file, uid_voc, mid_voc, cat_voc, batch_size, maxlen, shuffle_each_epoch=False)
    lens = []
    total = 0
    for src, _ in it:
        # src의 각 샘플: [uid, mid, cat, seq_mid, seq_cat, neg_seq_mid, neg_seq_cat]
        for row in src:
            L = len(row[3])  # seq_mid 길이 (이미 maxlen으로 잘려서 들어옴)
            lens.append(L)
            total += 1

    lens = np.array(lens)
    print(f"#samples={total}, min={lens.min()}, max={lens.max()}, mean={lens.mean():.2f}")
    for p in [50, 75, 90, 95, 99]:
        print(f" p{p}={np.percentile(lens, p):.1f}")
    # 간단한 히스토그램(0~100 구간)
    bins = [0,10,20,30,40,50,60,70,80,90,100]
    hist, edges = np.histogram(lens, bins=bins)
    print("\nHistogram (len ranges):")
    for i, h in enumerate(hist):
        print(f"  {edges[i]:>3.0f}~{edges[i+1]:>3.0f}: {h}")

if __name__ == "__main__":
    inspect_seq_lengths()  # 필요하면 파일명/파라미터 바꿔서 실행
