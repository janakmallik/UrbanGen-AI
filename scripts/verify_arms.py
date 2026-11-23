import json
s = json.load(open('outputs/week5_arms/summary.json'))

print('=== PER-ARM VERIFICATION ===')
for arm in ['A', 'C', 'D', 'D-138', 'D-bal']:
    r = s[arm]['42']
    print('Arm', arm)
    print('  seed:', r.get('seed'))
    print('  arm name:', r.get('arm'))
    print('  night n:', r['night']['n'])
    print('  day n:', r['day']['n'])
    print('  test n:', r['test']['n'])
    print('  night cm row sums:', [sum(row) for row in r['night']['confusion_matrix']])
    print('  day cm row sums:', [sum(row) for row in r['day']['confusion_matrix']])
    print()

print('=== LABEL IDENTITY CHECK ===')
labels_A = s['A']['42']['night']['labels']
for arm in ['C', 'D', 'D-138', 'D-bal']:
    labels_x = s[arm]['42']['night']['labels']
    same = labels_A == labels_x
    print('A vs', arm, ': night labels identical =', same)
