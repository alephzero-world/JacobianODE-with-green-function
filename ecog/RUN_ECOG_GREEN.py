"""Repository-root launcher for local CPU Green analysis."""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
CODE=ROOT/"code"

def resolve_arguments(arguments):
    result=list(arguments)
    for index,token in enumerate(result[:-1]):
        if token in {"--config","--output"}:
            value=Path(result[index+1])
            if not value.is_absolute(): result[index+1]=str((Path.cwd()/value).resolve())
    return result

if __name__=="__main__":
    raise SystemExit(subprocess.call([sys.executable,"-u","-B","-m","experiments.exp_ecog_green.run",*resolve_arguments(sys.argv[1:])],cwd=CODE))
