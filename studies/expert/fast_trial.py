"""Run the same audited search and record the cached inference runtime."""
import trajectories
from fast_policy import patch,build


if __name__=='__main__':
    with patch.object(trajectories.base,'build',build):trajectories.main()
