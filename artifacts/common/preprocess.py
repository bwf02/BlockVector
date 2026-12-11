from os import walk
import numpy as np

# !/usr/bin/env python3
import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.pyplot as figure
import os
import math
import numpy as np
import utils.config as config

def getData(subdata_nums=10, num_elements_per_data=100):
    np.random.seed(10)
    data = [np.random.normal(i, i + 1, num_elements_per_data) for i in range(subdata_nums)]
    return data

def processData(file):
    assert os.path.exists(file), f"{file} not exists!"

    df = pd.read_csv(file)
    df = df.dropna()
    df[["algo", "m","n","k","bm","block_sz", "use_vec","nn_row","mm_col","error"]] = df[["algo", "m","n","k","bm","block_sz", "use_vec","nn_row","mm_col","error"]].astype(int)
    df[["density","speedup"]] = df[["density","speedup"]].astype(float)

    df.loc[df['algo'] == 4, 'nn_row'] = 2
    def get_mm_col(density):
        return config.sparsity_map.get(density, 'unknown')
    df.loc[df['algo'] == 4, 'mm_col'] = df.loc[df['algo'] == 4, 'density'].apply(get_mm_col)

    df.loc[(df['algo'] == 0) & (df['use_vec'] == 1), 'algo'] = 5

    df['sparsity'] = (100-100*(df['nn_row']/df['mm_col']))
    df.loc[df.algo==3, "sparsity"] = 50.0

    df = df[((df.error==0) & (df.bm<=df.m) & (df.speedup!=0)) | (df.algo==3)].sort_values(by="speedup", ascending=False).groupby(by=["algo","sparsity","m","n","k","bm","block_sz"]).first().reset_index()

    return df

def selectData(df, lib_id, vector_length):

    if vector_length is None: vector_length = 32

    if lib_id == 0 or lib_id == 5:
        df = df[df["algo"] == lib_id].sort_values(by="speedup", ascending=False).groupby(by=["algo","sparsity","m","n","k"]).first().reset_index()
    elif lib_id == 1 or lib_id == 3:
        df = df[df["algo"] == lib_id]
    elif lib_id == 2 or lib_id == 4:
        df = df[(df["algo"] == lib_id) & (df["bm"] == vector_length)]
    else:
        raise ValueError("Invalid lib_id")
    return df

if __name__ == "__main__":
    file_path = "artifacts/results/sec5_main_results/bert_large.csv"
    df = processData(file_path)
    df = selectData(df, 4, None)

    sparsity_speedup = df.groupby('sparsity')['speedup'].apply(list)
    data = [i for i in sparsity_speedup]
    print(type(data))
