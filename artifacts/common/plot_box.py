import matplotlib.pyplot as plt
import numpy as np
from common.preprocess import getData, processData, selectData

def plotBox(names, datas, positions, colors, ax, xlabel, yticks=None, ylabel=None, ylog=False, title=None,
               rotation=25, fontsize=14, widths=0.1, linewidth=2, markersize=5, specify_name=None, specify_color=None):
    
    ax.axhline(y=1, color='#377D22', linestyle='--')

    for name, data, pos, c in zip(names, datas, positions, colors):
        if not data: continue
        if specify_name and name != specify_name: continue
        if specify_name: 
            data = [data[i] for i in [0,1,3,4,6]]
            c = specify_color
            pos = [i for i in range(len(data))]
            
            
        if name == "CusparseLt": 
            pos = pos[0:1]

        mean = [np.mean(d) for d in data]
        ax.boxplot(data, patch_artist=True, positions=pos, widths=widths,
                boxprops=dict(facecolor=c, color=c),
                whiskerprops=dict(color=c, linewidth=linewidth),
                flierprops=dict(markeredgecolor=c, markerfacecolor="none", marker='o', markersize=markersize),
                medianprops=dict(color='white', linewidth=linewidth),
                capprops=dict(color=c, linewidth=linewidth)
                )
        ax.plot(pos, mean, '--', color=c, markersize=markersize)

    if ylog: ax.set_yscale('log')
    if ylabel: ax.set_ylabel(ylabel, fontsize=fontsize)
    if title: ax.set_title(title, fontsize=fontsize)
    if yticks: 
        ax.set_yticks(yticks)
        ax.set_yticklabels(["$%.1f$" % y for y in yticks], fontsize=fontsize, rotation=0)

    ax.grid(True, which='major', axis='y')

    if specify_name:
        xlabel = [xlabel[i] for i in [0,1,3,4,6]]

    ax.set_xticks([i + 0.4 for i in range(len(xlabel))])
    ax.set_xticklabels(xlabel, rotation=rotation, fontsize=fontsize)

    ax.tick_params(axis='x', labelsize=fontsize)
    ax.tick_params(axis='y', labelsize=fontsize)
    ax.get_yaxis().set_tick_params(which='minor', size=0)
    ax.get_yaxis().set_tick_params(which='minor', width=0)
    ax.get_yaxis().set_ticks_position('none')

    if specify_name:
        return mean
    else:
        return None



def plotAxeBox(file_path, vector_length, yticks, y_title, title, axe, config, specify_name=None, specify_color=None):
    df = processData(file_path)
    datas = []
    for name in config.names:
        lib_id = config.lib_ids[name]
        df_ = selectData(df, lib_id, vector_length)
        data_ = df_.groupby('sparsity')['speedup'].apply(list)
        data = [i for i in data_]
        datas.append(data)

    mean = plotBox(config.names, datas, config.positions, config.colors, axe, config.sparsity, yticks, y_title, 
            ylog=True, title=title, specify_name=specify_name, specify_color=specify_color)
    
    if mean:
        return mean
    else:
        return None

def get_data(file_path, vector_length, config):
    df = processData(file_path)
    datas = []
    for name in config.names:
        lib_id = config.lib_ids[name]
        df_ = selectData(df, lib_id, vector_length)
        df_ = df_.sort_values(by='m')
        data_ = df_.groupby('sparsity')['speedup'].apply(list)
        data = [i for i in data_]
        datas.append(data)
    datas = [i[-1] for i in datas[-2:]]
    return datas


def plot_comparison(list1, list2, ax, xoffset=0.1, hline_width=0.1, yticks=None, ylabel=None,
             ylog=True, fontsize=14):
    """
    绘制两个列表之间的对应点连线图，带水平线段并标注差值
    
    参数:
    list1: dlmc
    list2: bert
    ax: matplotlib轴对象
    xoffset: x轴偏移量
    hline_width: 水平线的宽度
    yticks: y轴刻度
    ylabel: y轴标签
    ylog: 是否使用对数坐标
    fontsize: 字体大小
    """
    if len(list1) != len(list2):
        raise ValueError("两个列表长度必须相同")
    
    # 生成x轴位置
    x = np.arange(len(list1))
    
    # 设置对数坐标（在绘制线条之前）
    if ylog:
        ax.set_yscale('log')
    
    # 计算y轴范围
    y_min = min(min(list1), min(list2))
    y_max = max(max(list1), max(list2))
    
    # 设置合适的y轴范围
    if ylog:
        y_range_factor = (y_max / y_min) ** 0.1
        ax.set_ylim(y_min / y_range_factor, y_max * y_range_factor)
    else:
        y_range = y_max - y_min
        ax.set_ylim(y_min - y_range * 0.1, y_max + y_range * 0.1)
    
    # 添加连线和差值标注
    for i in range(len(list1)):
        y_min = min(list1[i], list2[i])
        y_max = max(list1[i], list2[i])
        
        x_pos = i - xoffset
        
        # 绘制垂直连线和水平线
        ax.vlines(x=x_pos, ymin=y_min, ymax=y_max,
                 colors='red', linestyles='--', alpha=0.5, zorder=1)
        
        ax.hlines(y=y_min, xmin=x_pos-hline_width, xmax=x_pos+hline_width,
                 colors='red', linestyles='-', alpha=0.5, zorder=1)
        ax.hlines(y=y_max, xmin=x_pos-hline_width, xmax=x_pos+hline_width,
                 colors='red', linestyles='-', alpha=0.5, zorder=1)
        
        # 计算标注位置和差值
        if ylog:
            diff = list2[i] - list1[i]
            label = f'Δ={diff:.1f}'
            mid_y = (list1[i] + list2[i]) / 2
        else:
            diff = list2[i] - list1[i]
            label = f'Δ={diff:.1f}'
            mid_y = (list1[i] + list2[i]) / 2
        
        # 添加差值标注
        ax.annotate(label,
                   xy=(x_pos, mid_y),
                   xytext=(-40, 0),
                   textcoords='offset points',
                   ha='left',
                   va='center',
                   bbox=dict(boxstyle='round,pad=0.5',
                           fc='yellow',
                           alpha=0.3),
                   zorder=2,
                   fontsize=fontsize)
    
    # 设置刻度和标签
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=fontsize)
    
    if yticks:
        ax.set_yticks(yticks)
        ax.set_yticklabels(["$%.1f$" % y for y in yticks], 
                          fontsize=fontsize, rotation=0)
    
    # 设置网格和刻度参数
    ax.grid(True, which='major', axis='y')
    ax.tick_params(axis='x', labelsize=fontsize)
    ax.tick_params(axis='y', labelsize=fontsize)
    ax.get_yaxis().set_tick_params(which='minor', size=0)
    ax.get_yaxis().set_tick_params(which='minor', width=0)
    ax.get_yaxis().set_ticks_position('none')
    
    # 确保x轴范围合适
    ax.set_xlim(-0.5, len(list1) - 0.5)