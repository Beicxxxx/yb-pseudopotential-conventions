#!/bin/bash
# Runs on a Linux cloud instance. Expects ~/pp (UPF) and ~/ybn (inputs, jobs.txt).
set -x
cd ~
curl -sL -o mf.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh && bash mf.sh -b -p ~/mf > /dev/null
~/mf/bin/mamba create -y -q -n qe -c conda-forge qe=7.6 openmpi > ~/mamba.log 2>&1
export OMP_NUM_THREADS=1
python3 - <<'P'
import pathlib
for f in pathlib.Path.home().joinpath('pp').glob('*.UPF'):
    out = []
    for l in f.read_text().splitlines():
        if len(l) > 1000 and '<' not in l:
            t = l.split(); out += ['  ' + '  '.join(t[i:i + 4]) for i in range(0, len(t), 4)]
        else:
            out.append(l)
    f.write_text('\n'.join(out) + '\n')
P
cd ~/ybn
cat jobs.txt | xargs -P 4 -I{} bash -c 'b={}; mkdir -p $b; cd $b; cp ../$b.in .; ~/mf/envs/qe/bin/mpirun --bind-to none -x OMP_NUM_THREADS=1 -np 4 ~/mf/envs/qe/bin/pw.x -nk 4 -in $b.in > $b.out 2>&1; echo "$(date -u +%H:%M) done $b $(grep -c "JOB DONE" $b.out) $(grep -c "End final coordinates" $b.out)" >> ../progress.log; rm -rf tmp'
echo ALL_DONE >> ~/ybn/progress.log
