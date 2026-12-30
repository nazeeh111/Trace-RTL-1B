"""Cross-check a closed-form adjoint against the differentiable reference."""
from expectation import Path, torch, sha, require, metric, menu, round_plan, time
from practice import simulation
import argparse
import ctypes as C


def code():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_suffix('.cpp').read_bytes())


class Conditioner:
    """Batched proposals for a single frozen price vector, on the CPU."""

    def __init__(self, path):
        op = C.CDLL(str(path.resolve())).condition
        op.restype = C.c_int
        op.argtypes = [C.c_int]*5 + [C.c_double] + [C.c_void_p]*12
        self.op = op

    def __call__(self, h, price, p, fees, separate=False):
        h.verify(p)
        k, n = len(p), h.n
        x = p.detach().double()
        x = (x/x.sum(-1, keepdim=True)).contiguous()
        fees = fees.detach().double().contiguous()
        track = x.new_empty(k, n+1)
        require(k>0 and fees.shape==(k,) and (fees>=0.).all(), 'bad fees')
        require(h.route.dtype==h.demand.dtype==torch.long and h.route.ndim==1
                and h.route.shape==h.demand.shape, 'bad routing')
        args = [a.detach().double().contiguous() for a in price.arrays()]
        shapes = [(1, h.r), (1,n,n), (1,), (1,n,n), (1,n,n), (1,n+1), (1,)]
        require([tuple(a.shape) for a in args]==shapes, 'single price required')
        values = [h.route, h.demand, *args, fees, x, track]
        require(all(a.device.type=='cpu' and a.is_contiguous() for a in values), 'storage')
        status = self.op(n, h.r, len(h.route), k, int(separate), price.beta,
                         *(a.data_ptr() for a in values))
        require(status==0, f'conditioning status {status}')
        require(torch.isfinite(track).all() and (track.diff(dim=-1)<=1.e-7).all(), 'descent')
        return x, track


def reference(h, price, p, fee, separate):
    x = p.detach().clone()
    x = x/x.sum(2, keepdim=True)
    left = (x>0).sum(-1)>1
    record = []
    for j in range(h.n+1):
        x.requires_grad_(True)
        value = metric(h, price, x, fee, separate)
        record.append(value.detach())
        if not left.any():
            continue
        grad = torch.autograd.grad(value.sum(), x)[0]
        with torch.no_grad():
            shift = grad - (grad*x).sum(2, keepdim=True)
            change, best = shift.masked_fill(~h.mask, float('inf')).min(2)
            rows = change.masked_fill(~left, float('inf')).argmin(1)
            ids = torch.where(left.any(1))[0]
            rows = rows[ids]
            x[ids, rows, :] = 0.
            x[ids, rows, best[ids, rows]] = 1.
            left[ids, rows] = False
    return x.detach(), torch.stack(record, 1)


def test(path):
    torch.set_num_threads(1)
    t = time.process_time()
    native = Conditioner(path)
    g = torch.Generator().manual_seed(694137)
    fee = torch.tensor([0., 1.25, 23., 280.], dtype=torch.float64)
    count = moves = 0
    maximum = 0.
    for n in (2, 3, 5, 9, 11, 15, 23, 31):
        for shape in range(4):
            h = menu(n, shape)
            price = simulation(h, 1, g).freeze()
            batch = price.cut(torch.zeros(len(fee), dtype=torch.long))
            p = torch.randn(len(fee), n, n, dtype=torch.float64, generator=g)
            p = (3.*p).masked_fill(~h.mask, -torch.inf).softmax(-1)
            # Include definite demands and a fully materialized circuit.
            p[-1] = torch.eye(n, dtype=torch.float64)
            p[1, 1] = 0.
            p[1, 1, 0] = 1.
            for separate in (False, True):
                x, hist = native(h, price, p, fee, separate)
                y, trial = reference(h, batch, p, fee, separate)
                exact = round_plan(h, batch, p, fee, True, separate)
                gap = (hist-trial).abs().max().item()
                maximum = max(maximum, gap)
                require(torch.equal(x, y) and torch.equal(x, exact), 'different vertex')
                require(gap < 1.e-7 and (hist.diff(dim=1)<=1.e-7).all(), 'different objective')
                count += len(fee)
                moves += int(((p>0).sum(2)>1).sum())
    print('matched', count, 'vertices', moves, 'row decisions', 'maximum error',
          maximum, 'CPU', time.process_time()-t, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path)
    test(parser.parse_args().native)
