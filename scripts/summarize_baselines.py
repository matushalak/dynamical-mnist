"""Write detailed baseline tables and a compact animated README gallery."""
import argparse
import json
from pathlib import Path

LABELS = {
    'sinusoid_1d':'Sinusoid 1D intensity',
    'rossler_periodic':'Rössler period 1',
    'vanderpol_relaxation':'Van der Pol relaxation',
    'sinusoid_3d':'Sinusoids 3D',
    'lorenz':'Lorenz',
}
START='<!-- baseline-results:start -->'
END='<!-- baseline-results:end -->'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    args=parser.parse_args()
    data=json.loads(args.results.read_text())
    if set(data['results']) != set(LABELS):
        raise ValueError('results need the complete five-task benchmark')
    for result in data['results'].values():
        if set(result['models']) != {'mlp','transformer','mamba'}:
            raise ValueError('each task needs all three models')
    if data.get('layout_mode')!='rgb' or data['train_horizons']!=list(range(25,101)):
        raise ValueError('expected RGB benchmark with training horizons 25–100')
    if data['horizons']!=[1,25,50,100,150,200,250] or data['context']!=25:
        raise ValueError('expected 25 context frames and evaluation through 250')
    def triple(result,h):
        return ' / '.join(f"{1000*result['models'][a]['metrics'][str(h)]['pixel_mse']:.2f}"
                         for a in ('mlp','transformer','mamba'))
    rows=['# Baseline results', '',
        'Jointly trained CNN encoder → latent dynamics → CNN decoder, using MLP,',
        'Transformer, or Mamba dynamics. RGB is the main layout; the 1D sinusoid',
        'uses global intensity.', '',
        f"Seed {data['seed']}; {data['train_samples']} training and {data['test_samples']} official test MNIST templates;",
        f"{data['joint_steps']:,} joint updates per model/task, batch size {data['batch_size']}.",
        'Training horizons are sampled uniformly from every integer 25–100. Evaluation',
        'observes 25 frames, then generates 250 frames autonomously without resets.', '',
        'Each cell is **MLP / Transformer / Mamba**. Values are **pixel MSE × 1,000**',
        '(lower is better), averaged over predictions 1 through H. The same uninterrupted',
        'rollout supplies all horizons.', '',
        '## Within the training horizon', '',
        '| Task | H=1 | H=25 | H=50 | H=100 |','|---|---:|---:|---:|---:|']
    for name,label in LABELS.items():
        rows.append('| '+label+' | '+' | '.join(triple(data['results'][name],h) for h in (1,25,50,100))+' |')
    rows+=['','## Extrapolation beyond training','',
           'The last column scores only frames 101–250, excluding the first 100.', '',
           '| Task | H=150 | H=200 | H=250 | Steps 101–250 only |','|---|---:|---:|---:|---:|']
    for name,label in LABELS.items():
        result=data['results'][name]
        tail=' / '.join(f"{1000*(250*result['models'][a]['metrics']['250']['pixel_mse']-100*result['models'][a]['metrics']['100']['pixel_mse'])/150:.2f}"
                        for a in ('mlp','transformer','mamba'))
        rows.append('| '+label+' | '+triple(result,150)+' | '+triple(result,200)+' | '+triple(result,250)+' | '+tail+' |')
    rows += ['', '## Where rollout error grows', '',
        'These are separate 50-frame windows, not cumulative averages. The 51–100',
        'window is inside the training range; the next three windows are extrapolation.',
        'Each cell remains MLP / Transformer / Mamba, in pixel MSE × 1,000.',
        'Comparing consecutive windows reveals late drift that prefix averages can hide.', '',
        '| Task | Frames 51–100 | Frames 101–150 | Frames 151–200 | Frames 201–250 |',
        '|---|---:|---:|---:|---:|']
    for name,label in LABELS.items():
        windows=[]
        for lo,hi in ((50,100),(100,150),(150,200),(200,250)):
            windows.append(' / '.join(f"{1000*(hi*data['results'][name]['models'][a]['metrics'][str(hi)]['pixel_mse']-lo*data['results'][name]['models'][a]['metrics'][str(lo)]['pixel_mse'])/(hi-lo):.2f}"
                                     for a in ('mlp','transformer','mamba')))
        rows.append('| '+label+' | '+' | '.join(windows)+' |')
    counts=data['results']['lorenz']['models']
    rows+=['','## Interpretation and provenance','',
        'These are fixed-budget, single-seed results, not converged architecture rankings.',
        'Pixel forecasting error includes reconstruction error. Compare architectures',
        'within a task: time steps and observation mappings differ between tasks.',
        'Use the animation to assess changing RGB as well as MSE: a model that settles',
        'near a typical image can still have a flat error curve.',
        'The test split was reused during development, so the results are exploratory.', '',
        'Total parameters including CNNs: '+', '.join(
            f"{a.upper() if a=='mlp' else a.title()} {counts[a]['parameters']:,}" for a in ('mlp','transformer','mamba'))+'.', '',
        'All 15 models were trained from scratch for this protocol. Historical measurements',
        'and source snapshots remain under `history/`. The previous five displayed tasks',
        'retain their checkpoints; checkpoints for the other eleven systems were removed.', '',
        '[Training protocol](README.md) · [Raw measurements](results.json) ·',
        '[Checkpoint audit](audit.json) · [Animated comparisons](../README.md#autoregressive-jax-baselines)']
    previous=json.loads(Path('baselines/history/rgb-h32-results.json').read_text())
    matched=all(previous.get(k)==data.get(k) for k in ('seed','test_indices','train_indices','joint_steps','batch_size','model'))
    rows += ['', '## Comparison with the previous protocol', '',
        'The table below averages H=100 pixel MSE equally over the same five tasks.',
        ('Both runs use the same 64 test templates, seed, architectures, and 1,000 updates.'
         if matched else 'Template selection, seed, architecture settings, or training budget also differ; consult the raw configurations.'),
        'The previous run used eight context frames and horizons 1–32; the new run',
        'uses 25 context frames and horizons 25–100. This changes both context and',
        'training horizon, and advances the forecast start along each test trajectory.',
        'Thus this is a descriptive protocol comparison, not an isolated horizon ablation.',
        '**H=100 is now within the training range**; H=250 remains the extrapolation test.', '',
        '| Model | Previous H=100 MSE × 1,000 | New H=100 MSE × 1,000 | Reduction |',
        '|---|---:|---:|---:|']
    for arch,label in (('mlp','MLP'),('transformer','Transformer'),('mamba','Mamba')):
        before=sum(previous['results'][t]['models'][arch]['metrics']['100']['pixel_mse'] for t in LABELS)/len(LABELS)
        after=sum(data['results'][t]['models'][arch]['metrics']['100']['pixel_mse'] for t in LABELS)/len(LABELS)
        rows.append(f'| {label} | {1000*before:.2f} | {1000*after:.2f} | {100*(1-after/before):.1f}% |')
    rows += ['', '[Previous raw measurements](history/rgb-h32-results.json). The previous',
             'checkpoints have not been reevaluated at 250 frames in this comparison.']
    Path('baselines/RESULTS.md').write_text('\n'.join(rows)+'\n')
    gallery=[START,'## Autoregressive JAX baselines','',
        '**CNN encoder → MLP / Transformer / Mamba dynamics → CNN decoder.**',
        'All modules train jointly on horizons sampled uniformly from 25–100 frames.',
        'Columns are the five dynamical systems; rows are Ground-truth RGB, MLP,',
        'Transformer, Mamba, and Ground-truth dynamics. All columns advance together',
        'through 25 context frames and 250 autonomous predictions, using the first',
        'held-out template. In the bottom row, each ground-truth system trajectory',
        'is colored by the RGB it induces in the image (grayscale for the 1D sinusoid).',
        'The marker follows the current frame. Trajectory colors fade to gray over 25 frames,',
        'so each new pass repaints the path. Playback loops restart the sequence.', '',
        '[Results tables](baselines/RESULTS.md) · [Protocol](baselines/README.md) ·',
        '[Dataset-to-Transformer notebook](examples/dataset_and_transformer.ipynb)', '']
    gallery += ['![Five systems as columns; ground-truth RGB, MLP, Transformer, Mamba, and RGB-colored ground-truth dynamics as rows](docs/baselines/rollouts.gif)', '']
    gallery += [END]
    readme=Path('README.md');text=readme.read_text()
    section='\n'.join(gallery)
    start=text.index(START);end=text.index(END)+len(END)
    readme.write_text(text[:start]+section+text[end:])
    Path('baselines/results.json').write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':main()
