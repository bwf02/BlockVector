from matplotlib.lines import Line2D

left=0.07 
bottom=0.11 
right=0.99 
top=0.91 
wspace=0.15 
hspace=0.3

colors = ["#22B14C", "#F09B59", "#10C7C4", "#A941AC", "#8267FF", "#F08784"]
names = ["CusparseLt", "Vectorsparse", "CLASP", "Sputnik", "Spatha", "BlockVector"]
lib_ids = dict(zip(names, [3, 5, 0, 1, 2, 4]))
sparsity = ["50%", "70%", "75%", "80%", "90%", "95%", "98%"]

widths = 0.1
sparsity_map = {
            0.5: 4,
            0.29: 7,
            0.25: 8,
            0.2: 10,
            0.1: 20,
            0.05: 40,
            0.02: 100
        }
positions = [[j + i * widths for j in range(len(sparsity))] for i in range(len(names))]

bert_yticks=[
        [0.15,0.3,0.5,1,2,4,6,10,18,28],
        [0.15,0.3,0.5,1,2,4,6,10,18,34],
        [0.15,0.3,0.5,1,2,4,6,10,16,28,44],
        [0.15,0.3,0.5,1,2,4,6,10,18,29],
        [0.15,0.3,0.5,1,2,4,6,10,15,24,37],
        [0.15,0.3,0.5,1,2,4,6,10,16,33,60],
        ]

dlmc_yticks=[
        [0.15,0.3,0.5,1,2,4,6],
        [0.15,0.3,0.5,1,2,4,6],
        [0.15,0.3,0.5,1,2,4,6,10,15],
        [0.15,0.3,0.5,1,2,4,6,10,18],
        [0.15,0.3,0.5,1,2,4,6,10,15,24],
        [0.15,0.3,0.5,1,2,4,6,10,18,29],
        ]

fontsize=14
legends = [Line2D([0], [0], color="#377D22", marker='none', markersize=8, label="cuBLAS", linestyle='--')] + [Line2D([0], [0], color=color, marker='s', markersize=8, label=name, linestyle='None') for name, color in zip(names, colors)]
