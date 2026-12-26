"""Post hoc scalar-separator diagnostic. Never writes to the frozen panel."""
import functools
import hashlib
import json
from pathlib import Path
import sys

import bounded


def check_support(original, supported):
    """A partial assignment with two required answers is unsynthesizable."""
    @functools.wraps(original)
    def safe(task, mode):
        if len(task.leaves) > 8 and not supported(
                task.leaves, task.care, task.target & task.care):
            return None
        return original(task, mode)
    return safe


def main():
    sys.path.insert(0, str(bounded.PANEL))
    import proof
    import models
    from lock import verify
    import scalar_bridge
    original = verify()
    if len(sys.argv) < 4 or '--development' in sys.argv or '--extra' in sys.argv:
        raise SystemExit('usage as for bounded.py with a separate output directory')
    out = Path(sys.argv[3])
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    target = out / 'support-check.json'
    if out.exists() and not target.is_file():
        raise ValueError('select a fresh output directory')
    plans = {'checked-'+key: [dict(row, support_check=code) for row in plan]
             for key, plan in original['recipe']['plans'].items()}
    body = json.dumps(plans, indent=2, sort_keys=True) + '\n'
    if target.exists() and target.read_text() != body:
        raise ValueError('different plan')
    if not target.exists():
        out.mkdir(parents=True, exist_ok=True)
        target.write_text(body)
    scalar_bridge.lift = check_support(scalar_bridge.lift, scalar_bridge.supported)
    sys.argv.extend(['--development', str(target)])
    bounded.main()


if __name__ == '__main__':
    main()
