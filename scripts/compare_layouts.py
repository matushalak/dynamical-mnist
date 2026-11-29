"""Compare existing native-3D RGB/striped runs with matching training protocols."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('striped',type=Path)
    parser.add_argument('rgb',type=Path)
    args=parser.parse_args()
    old=json.loads(args.striped.read_text());new=json.loads(args.rgb.read_text())
    for field in ('seed','train_indices','test_indices','context','horizons','train_horizons',
                  'batch_size','joint_steps','model','optimizer','objective','versions'):
        if old[field]!=new[field]:raise ValueError('Unmatched '+field)
    for path in ('baselines/models.py','baselines/training.py'):
        if old['source_sha256'][path]!=new['source_sha256'][path]:raise ValueError('Unmatched '+path)
    pairs={}
    for task,config in new['task_configs'].items():
        before=old['task_configs'].get(task,{})
        if before.get('layout')!='thirds' or config['layout']!='rgb':continue
        if {k:v for k,v in before.items() if k!='layout'}!={k:v for k,v in config.items() if k!='layout'}:continue
        if task not in old['results'] or task not in new['results']:continue
        if set(old['results'][task]['models'])!={'mlp','transformer','mamba'}:continue
        pair={}
        for model in ('mlp','transformer','mamba'):
            values={}
            for label,data in (('striped',old),('rgb',new)):
                record=data['results'][task]['models'][model]
                persistence=data['results'][task]['persistence']['100']['pixel_mse']
                mse=record['metrics']['100']['pixel_mse']
                values[label]=dict(pixel_mse_100=mse,persistence_mse_100=persistence,
                    persistence_skill_100=1-mse/persistence,
                    reconstruction_mse_100=record['reconstruction']['100']['pixel_mse'])
            pair[model]=values
        pairs[task]=pair
    if not pairs:raise ValueError('No completed matched native-3D tasks')
    summary={model:dict(rgb_higher_skill=sum(pair[model]['rgb']['persistence_skill_100']>
        pair[model]['striped']['persistence_skill_100'] for pair in pairs.values()),tasks=len(pairs))
        for model in ('mlp','transformer','mamba')}
    output=dict(description='Matched native-3D tasks: only image layout differs',
        metric='persistence_skill_100 = 1 - mean_pixel_MSE_1_to_100 / persistence_MSE_1_to_100',
        summary=summary,pairs=pairs)
    Path('baselines/history/layout_comparison.json').write_text(json.dumps(output,indent=2)+'\n')
    lines=['# RGB versus horizontal thirds', '',
        'This comparison uses the completed striped joint runs and their RGB counterparts.',
        'The selected native-3D configurations differ only in image layout. They share',
        'templates, dynamics settings, initialization, training windows/horizons, update',
        'budget, objective, and model implementation. Planar embeddings and unchanged',
        'global/patch tasks are excluded.', '',
        '**Score:** `1 − model MSE / persistence MSE`. Both MSEs average predicted frames',
        '1–100 before taking their ratio. Higher is better; zero matches last-frame persistence, and negative',
        'values are worse. Each layout uses its own persistence baseline because the',
        'pixel targets and spatial weighting differ. Each cell is **striped → RGB**.', '',
        '| Task | MLP | Transformer | Mamba |','|---|---:|---:|---:|']
    for task,pair in pairs.items():
        cells=[f"{pair[m]['striped']['persistence_skill_100']:.3f} → {pair[m]['rgb']['persistence_skill_100']:.3f}" for m in ('mlp','transformer','mamba')]
        lines.append('| '+task+' | '+' | '.join(cells)+' |')
    lines+=['','RGB has higher persistence-relative scores on '+', '.join(
        f"{summary[m]['rgb_higher_skill']}/{summary[m]['tasks']} tasks for {m}" for m in ('mlp','transformer','mamba'))+'.','',
        'This is a descriptive comparison of one seed and a fixed budget, not evidence',
        'of a general advantage for either layout. Reconstruction error is included in',
        'forecasting error. [Raw paired metrics](layout_comparison.json) also include',
        'pixel and reconstruction MSE for each layout.']
    Path('baselines/history/layout_comparison.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
