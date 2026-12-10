"""VS Code-friendly launcher for the ECoG JODE benchmark."""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
CODE=ROOT/"code"

def resolve_path_arguments(arguments):
    result=list(arguments); path_flags={"--config","--input-root","--output"}
    for index,token in enumerate(result[:-1]):
        if token in path_flags:
            value=Path(result[index+1])
            if not value.is_absolute(): result[index+1]=str((Path.cwd()/value).resolve())
    return result

def main():
    command=[sys.executable,"-u","-B","-m","experiments.exp_ecog_jode.run",*resolve_path_arguments(sys.argv[1:])]
    return subprocess.call(command,cwd=CODE)

if __name__=="__main__": raise SystemExit(main())
