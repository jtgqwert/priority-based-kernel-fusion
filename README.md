# Great Lakes Setup

Log into greatlakes

```
ssh <uniquename>@greatlakes.arc-ts.umich.edu
```

Clone the repo
```
git clone git@github.com:schavan04/priority-based-kernel-fusion.git
```

Load the modules

```
$ module load mamba
$ module load cuda
$ module load gcc
```

Set up conda

```
$ conda init
$ conda create --name compilers python=3.11.10
$ conda activate compilers
$ python -m pip install torch numpy
```

Then you can use the submit script to run the experiments
