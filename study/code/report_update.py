"""Generate the report appendix from verified experiment summaries."""
import csv
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def read(name):
    with (root/'tables'/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))
small=[r for r in read('small_stats') if r['metric']=='fast_fde']
extra=read('ablations')
pairs=read('budget17')
assert (len(small),len(extra),len(pairs))==(10,12,10)
def table(headers,rows):
    return '#tab('+str(len(headers))+',\n'+',\n'.join(','.join(f'[{x}]' for x in row) for row in [headers,*rows])+')\n'
def name(row):
    return ('G' if row['arch']=='gru' else 'T')+'-'+row['model'].replace('plus','+')
def nums(r,*keys):
    return [f'{float(r[k]):.2f}' for k in keys]
s='''= 补充实验与复现核验
== 小规模三种子对照
两种架构均在 5 万条轨迹上训练 50 轮。下表为高速碰撞双背景平均 FDE（像素），SD 为三个训练种子的样本标准差。
'''
s+=table(['模型','17','29','43','均值','SD'],[[name(r),*nums(r,'seed17','seed29','seed43','mean','sample_sd')] for r in small])
s+='\n相同种子 17 下的训练预算对照如下。数据量和轮次同时变化，差值衡量联合预算效应。\n'
s+=table(['模型','5 万 × 50','10 万 × 100','差值'],[[name(r),*nums(r,'small','large','delta')] for r in pairs])
s+='\n== 正则与数据量消融\nP+SIGReg 与同种子、同预算的 P 配对。固定更新次数实验使用 2,000、10,000、20,000 条嵌套轨迹，各训练 3,000 步。\n'
s+=table(['实验','模型','轨迹','更新','高速 FDE'],[[r['study'].split('_')[0],name(r),r['n'],r['updates'],*nums(r,'fast_fde')] for r in extra])
s+='\n'
for r in extra:
    if r['study'].startswith('E4'):
        base=next(x for x in small if x['arch']==r['arch'] and x['model']=='P')
        s+=f"{name(r)} 加正则后的 FDE 为 {float(r['fast_fde']):.2f} px，同预算 P 为 {float(base['seed17']):.2f} px。\n"
for k in ['P','J','W']:
    runs=sorted((r for r in extra if r['study'].startswith('E5') and r['model']==k),key=lambda r:int(r['n']))
    s+=f"{k} 在三档数据量下的 FDE 依次为 "+'、'.join(f"{float(r['fast_fde']):.2f}" for r in runs)+' px。该消融使用种子 17。\n'
s+='\n#image("fixed_updates.svg", width:100%)\n#cap[*Figure.* High-speed collision FDE at fixed optimization steps.]\n'
s+='\n== 读出器与数据\n40 组主实验及 12 组补充实验均归档可重载的冻结读出器。资源表记录训练显存、耗时、批量 64 的前向时延以及与已保存预测坐标的最大差值。\n'
for f,caption in [('scale100_contact','Position error aligned to contact'),('scale100_background','Background shift versus forecasting error')]:
    s+=f'\n#image("{f}.png", width:100%)\n#cap[*Figure.* {caption}.]\n'
(root/'report/source/supplement.typ').write_text(s)
