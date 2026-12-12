
import numpy as np

F_LUT = np.array([0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)

def _chunks(n, step):
    for s in range(0, n, step):
        yield slice(s, min(n, s + step))

def evaluate(det, gt, conf, match_iou=0.0, undef_frac=0.5, zstep=8):
    assert det.shape == gt.shape == conf.shape, f"Shape mismatch: {det.shape}, {gt.shape}, {conf.shape}"
    Z = det.shape[0]
    G = int(gt.max())
    D = int(det.max())

    area_d = np.zeros(D + 1, np.int64)
    und_d = np.zeros(D + 1, np.int64)
    area_g = np.zeros(G + 1, np.int64)
    hist_g = np.zeros((G + 1) * 5, np.int64)

    for sl in _chunks(Z, zstep):
        d, g, c = det[sl], gt[sl], conf[sl]
        area_d += np.bincount(d.ravel(), minlength=D + 1)
        area_g += np.bincount(g.ravel(), minlength=G + 1)
        u = (c == 1)
        if u.any():
            und_d += np.bincount(d[u].ravel(), minlength=D + 1)
        m = g > 0
        if m.any():
            hist_g += np.bincount(g[m].astype(np.int64) * 5 + c[m], minlength=(G + 1) * 5)

    hist_g = hist_g.reshape(G + 1, 5)
    hist_g[:, 0] = 0
    code_g = hist_g.argmax(1)
    present_g = area_g > 0
    present_g[0] = False
    C_g = F_LUT[code_g]
    defined_g = present_g & (code_g >= 2)
    undef_g = present_g & (code_g == 1)

    present_d = area_d > 0
    present_d[0] = False
    ignored_d = present_d & (und_d > undef_frac * area_d)

    keys, cnts = [], []
    for sl in _chunks(Z, zstep):
        d, g = det[sl], gt[sl]
        m = (d > 0) & (g > 0)
        if m.any():
            k = d[m].astype(np.int64) * (G + 1) + g[m]
            u, c = np.unique(k, return_counts=True)
            keys.append(u)
            cnts.append(c)

    if keys:
        allk, allc = np.concatenate(keys), np.concatenate(cnts)
        uk, inv = np.unique(allk, return_inverse=True)
        inter = np.bincount(inv, weights=allc).astype(np.int64)
        pd_idx, pg_idx = uk // (G + 1), uk % (G + 1)
        keep = (~ignored_d[pd_idx]) & defined_g[pg_idx]
        pd_idx, pg_idx, inter = pd_idx[keep], pg_idx[keep], inter[keep]
        iou = inter / (area_d[pd_idx] + area_g[pg_idx] - inter)
    else:
        pd_idx = pg_idx = inter = np.zeros(0, np.int64)
        iou = np.zeros(0)

    matched_g = np.zeros(G + 1, bool)
    matched_d = np.zeros(D + 1, bool)
    iou_g = np.zeros(G + 1)

    if len(pd_idx):
        order = np.argsort(-iou, kind="stable")
        pd_o, pg_o, iou_o = pd_idx[order], pg_idx[order], iou[order]
        best_g_of_d = np.full(D + 1, -1, np.int64)
        best_d_of_g = np.full(G + 1, -1, np.int64)
        ud, i1 = np.unique(pd_o, return_index=True)
        best_g_of_d[ud] = pg_o[i1]
        ug, i2 = np.unique(pg_o, return_index=True)
        best_d_of_g[ug] = pd_o[i2]
        mut = (best_g_of_d[pd_o] == pg_o) & (best_d_of_g[pg_o] == pd_o) & (iou_o > match_iou)
        md, mg, mi = pd_o[mut], pg_o[mut], iou_o[mut]
        matched_d[md] = True
        matched_g[mg] = True
        iou_g[mg] = mi

    W_TP = float((C_g * matched_g)[defined_g].sum())
    W_FN = float((C_g * (~matched_g))[defined_g].sum())
    valid_d = present_d & (~ignored_d)
    FP = int((valid_d & (~matched_d)).sum())
    seg_num = float((C_g * iou_g)[defined_g & matched_g].sum())

    prec = W_TP / (W_TP + FP) if (W_TP + FP) > 0 else 0.0
    rec = W_TP / (W_TP + W_FN) if (W_TP + W_FN) > 0 else 0.0
    f1 = (2.0 * W_TP / (2.0 * W_TP + FP + W_FN)) if (2.0 * W_TP + FP + W_FN) > 0 else 0.0
    seg = (seg_num / (W_TP + W_FN + FP)) if (W_TP + W_FN + FP) > 0 else 0.0

    num = denA = extra = 0.0
    for sl in _chunks(Z, zstep):
        d, c = det[sl], conf[sl]
        f = F_LUT[c]
        A = c >= 2
        B = (d > 0) & (c != 1) & (~ignored_d[d])
        denA += float(f.sum())
        num += float(f[A & B].sum())
        extra += float((B & (~A)).sum())
    wiou = num / (denA + extra) if (denA + extra) > 0 else 0.0

    return dict(
        W_F1=f1, W_Prec=prec, W_Recall=rec, W_IoU=wiou, W_SEG=seg,
        W_TP=W_TP, W_FN=W_FN, FP=FP,
        n_det=int(present_d.sum()), n_det_ignored=int(ignored_d.sum()),
        n_gt_defined=int(defined_g.sum()), n_gt_undefined=int(undef_g.sum()),
        n_matched=int(matched_g[defined_g].sum()),
    )
