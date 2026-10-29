"""Build the RuleCOSI+ reference ("oracle") used by test_reproduction.py.

The oracle is RuleCOSI+ 0.0.2 (GitHub commit cd7acee) with exactly the two
fixes that the current exact mode is meant to add, and nothing else:

1. a working ``_simplify_conditions`` (0.0.2's version returns its input
   unchanged);
2. merge-time simplification of the merged antecedent (RuleCOSI+ paper,
   Procedure 1, line 5).

Usage:
    git clone https://github.com/jobregon1212/rulecosi.git rc002
    git -C rc002 checkout cd7acee
    python build_oracle.py rc002 <current rulecosi source root> <out_dir>

Then set RULECOSI_ORACLE=<out_dir> before running pytest.
"""
import re
import shutil
import sys
from pathlib import Path


def _method(src, name):
    i = src.index(f'    def {name}(self')
    j = src.index('\n    def ', i + 10)
    return src[i:j]


def main(src002, current_root, out):
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(Path(src002) / 'rulecosi', out / 'rulecosi')
    p = out / 'rulecosi' / '_rulecosi.py'
    s = p.read_text(encoding='utf-8')
    cur = (Path(current_root) / 'rulecosi' / '_rulecosi.py').read_text(encoding='utf-8')
    # fix 1: working _simplify_conditions (no other logic is taken over)
    s = s.replace(_method(s, '_simplify_conditions'), _method(cur, '_simplify_conditions'))
    # fix 2: merge-time simplification
    old = '                r1_AUr2_A = set(r1.A.union(r2.A))'
    assert s.count(old) == 1, 'unexpected 0.0.2 source'
    s = s.replace(old, '                r1_AUr2_A = set(self._simplify_conditions('
                       'set(r1.A.union(r2.A))))')
    p.write_text(s, encoding='utf-8')
    print(f'oracle written to {out}')


if __name__ == '__main__':
    main(*sys.argv[1:4])
