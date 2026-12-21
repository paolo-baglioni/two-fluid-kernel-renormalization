#!/usr/bin/env python3
"""
run.py -- entry point for the HMC runs of Figure 3.

It runs ../hmc-code/main.py, without modifying it, and adds from the outside only what Figure 3 needs and
the sampler does not have:

    --task two_index --gamma G   Gaussian inputs, y = erf(eta_1) + G erf(eta_2)   (teacher_data.py)
    --keepConfigs                keep a copy of every checkpointed configuration in <run>/configs/
                                 (the sampler overwrites lastConfig.npz; Figure 3(e) needs more than one sample)

It also puts gamma and a non-default dataSeed into the run name: the sampler's name omits dataSeed, so runs
that differ only in the data would otherwise share a folder and one would "restart" from the other's chain.
All other options are those of the sampler:  python run.py -h
"""
import glob
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HMC = os.path.join(os.path.dirname(HERE), "hmc-code")     # the sampler, not modified
sys.path[:0] = [HMC, HERE]

import numpy as np

import data
import main as sampler
from teacher_data import MultiIndexTeacherData

DEFAULT_DATA_SEED = 1234

_build_parser = sampler.build_parser
_parameters = sampler.parameters
_run_name = sampler.run_name
_run = sampler.run
_make_data = data.make_data


def build_parser():
    p = _build_parser()
    for action in p._actions:
        if action.dest == "task":
            action.choices = list(action.choices) + ["two_index"]
    g = p.add_argument_group("added by run.py")
    g.add_argument("--gamma", type=float, default=None, help="two_index: weight of the second teacher unit")
    g.add_argument("--keepConfigs", action="store_true", help="copy every checkpointed configuration to <run>/configs/")
    return p


def run_name(prm):
    name = _run_name(prm)
    if prm["task"] == "two_index":
        name += f"_gamma_{prm['gamma']:g}"
    if prm["dataSeed"] != DEFAULT_DATA_SEED:
        name += f"_dataSeed_{prm['dataSeed']}"
    return name


def parameters(argv):
    prm = _parameters(argv)
    if prm["task"] == "two_index":
        if prm["gamma"] is None:
            raise SystemExit("--task two_index needs --gamma")
        if prm["act"] != "erf":
            raise SystemExit("--task two_index is defined for the erf student and teacher of Figure 3")
    elif prm["gamma"] is not None:
        raise SystemExit("--gamma is only used by --task two_index")
    prm["command"] = prm["command"].replace("python3 main.py", "python3 run.py", 1)
    return prm


def run(prm):
    def make_data(task, N0, N1, act, P, Pt, **kw):
        if task == "two_index":
            teacher = MultiIndexTeacherData(N0, (1.0, prm["gamma"]), dataSeed=kw["dataSeed"])
            return teacher.make(P, Pt)
        return _make_data(task, N0, N1, act, P, Pt, **kw)

    data.make_data = make_data                      # sampler.run imports it from the module when it starts
    savez = np.savez
    if prm["keepConfigs"]:
        configs = os.path.join(prm["folder"], "configs")
        if not prm["resume"]:
            shutil.rmtree(configs, ignore_errors=True)
        os.makedirs(configs, exist_ok=True)

        def savez_and_keep(file, *args, **kwargs):
            savez(file, *args, **kwargs)
            if os.path.basename(str(file)) == "lastConfig.npz":
                n = len(glob.glob(os.path.join(configs, "config_*.npz")))
                shutil.copyfile(file, os.path.join(configs, f"config_{n:05d}.npz"))

        np.savez = savez_and_keep
    try:
        _run(prm)
    finally:
        np.savez = savez
        data.make_data = _make_data


sampler.build_parser = build_parser
sampler.PARAMETER_KEYS = sampler.PARAMETER_KEYS + ["gamma", "keepConfigs"]
sampler.run_name = run_name
sampler.parameters = parameters
sampler.run = run


if __name__ == "__main__":
    sampler.main()
