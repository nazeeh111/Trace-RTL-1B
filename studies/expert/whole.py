"""Run the whole-design observational experiment and earlier controls."""
from visible import compare,Path,ATTEMPTS,argparse


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('input','cases','out','plan'):p.add_argument(name,type=Path)
    p.add_argument('methods',nargs='+')
    for name in ('only','arms'):p.add_argument('--'+name,nargs='+')
    for name in ('plan-only','register','references-only','nangate45-2ns'):
        p.add_argument('--'+name,action='store_true')
    for k,v in dict(sites=80,beam=4,limit=10,slots=ATTEMPTS).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--compact',type=Path)
    compare(p.parse_args())


if __name__=='__main__':main()
