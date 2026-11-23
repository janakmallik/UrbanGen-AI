import json, numpy as np, sys
sys.path.insert(0, '.')
from scripts.train_week5_augmented_arms_v3 import paired_bootstrap, _night_macro_f1, _night_res_recall

s = json.load(open('outputs/week5_arms/summary.json'))
labels = np.array(s['A']['42']['night']['labels'])

for arm_b in ['C', 'D', 'D-138', 'D-bal']:
    for arm_a in ['A', 'C', 'D', 'D-138']:
        if arm_a == arm_b:
            continue
        preds_a = np.array(s[arm_a]['42']['night']['predictions'])
        preds_b = np.array(s[arm_b]['42']['night']['predictions'])
        mf1 = paired_bootstrap(labels, preds_a, preds_b, _night_macro_f1)
        rec = paired_bootstrap(labels, preds_a, preds_b, _night_res_recall)
        print(arm_b + ' - ' + arm_a + ':')
        print('  macro-F1: delta=%+.4f  CI=[%+.4f, %+.4f]' % (mf1['mean'], mf1['ci_low'], mf1['ci_high']))
        print('  res recall: delta=%+.4f  CI=[%+.4f, %+.4f]' % (rec['mean'], rec['ci_low'], rec['ci_high']))
        print()
