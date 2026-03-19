import numpy as np


def topk_herb_compat(candidate_herb, herb_list, herb2id, herb_ppmi, k=3):

    if candidate_herb not in herb2id:
        return 0.0

    cid = herb2id[candidate_herb]

    scores = []

    for h in herb_list:

        if h == candidate_herb:
            continue

        if h not in herb2id:
            continue

        hid = herb2id[h]

        scores.append(herb_ppmi[cid, hid])

    if len(scores) == 0:
        return 0.0

    scores = sorted(scores, reverse=True)

    topk = scores[:k]

    return float(np.mean(topk))


def symptom_herb_compat(symptoms, herb, sym2id, herb2id, sh_mat):

    if herb not in herb2id:
        return 0.0

    hid = herb2id[herb]

    scores = []

    for s in symptoms:

        if s not in sym2id:
            continue

        sid = sym2id[s]

        scores.append(sh_mat[sid, hid])

    if len(scores) == 0:
        return 0.0

    return float(np.mean(scores))