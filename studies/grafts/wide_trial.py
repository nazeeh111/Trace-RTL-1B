"""Repeat the same study with a solver that supports the full row budget."""
from wideclient import Path,open_solver
from inward import sha
import commission
from unittest.mock import patch
import runpy


def main():
    home=Path(__file__).resolve().parent
    def service(cfg):
        if cfg.writer!='sweep256':raise ValueError('expected wide comparison')
        return open_solver(cfg)
    with patch.object(commission,'worker',service):
        runpy.run_path(str(home/'tandem.py'),run_name='__main__')


if __name__=='__main__':main()
