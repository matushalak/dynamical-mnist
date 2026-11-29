"""Joint CNN + dynamics training on variable autoregressive horizons.

Only official MNIST training images enter optimization. CNN architectures and
initializations are matched; every model trains its own visual weights jointly
with its dynamics. Sampled windows/horizons and update budgets are matched.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
import platform
import shutil
from pathlib import Path
import time
from zipfile import ZipFile, ZIP_DEFLATED
import jax
import jax.numpy as jnp
import numpy as np
import optax
from dynamical_mnist import Dynamics, generate, load_mnist
from .models import ARCHITECTURES, init_model, encode, decode, rollout, parameter_count
from .training import TRAIN_HORIZONS, make_optimizer, make_train_step, train_model
from .train import save_checkpoint


# Proper rotation with plane normal (1,1,1)/sqrt(3); all RGB coordinates
# depend on the two embedded signals. It is identical for every class/task.
PLANAR_RGB_ROTATION = (
    (1/np.sqrt(2), -1/np.sqrt(6), 1/np.sqrt(3)),
    (0., 2/np.sqrt(6), 1/np.sqrt(3)),
    (-1/np.sqrt(2), -1/np.sqrt(6), 1/np.sqrt(3)),
)


def task_configs(layout_mode='rgb'):
    if layout_mode not in ('rgb', 'striped'):
        raise ValueError('layout_mode must be rgb or striped')
    common = dict(frames=40)
    tasks = {}
    for dim, layout in ((1, 'global'), (2, 'halves'), (3, 'thirds')):
        tasks[f'sinusoid_{dim}d'] = Dynamics(layout=layout,
            frequencies=(.25,.375,.5)[:dim], phases=(0.,np.pi/2,np.pi/4)[:dim], **common)
    for preset, center, scale, zscale in (
            ('periodic',.15,3.5,.3), ('period2',2.5,6.,3.),
            ('period4',3.4,6.,4.), ('chaotic',4.5,6.,5.)):
        tasks['rossler_'+preset] = Dynamics(system='rossler',preset=preset,layout='thirds',
            dt=.16,substeps=16,burn_in=30000,center=(0.,0.,center),scale=(scale,scale,zscale),**common)
    tasks['lorenz'] = Dynamics(system='lorenz',layout='thirds',burn_in=2000,**common)
    for name, mu, scale in (('smooth',.2,(2.,2.)),('relaxation',3.,(2.,5.))):
        tasks['vanderpol_'+name] = Dynamics(system='vanderpol',layout='halves',parameters={'mu':mu},
            dt=.12,substeps=12,burn_in=10000,scale=scale,**common)
    tasks['fitzhugh_nagumo'] = Dynamics(system='fitzhugh_nagumo',layout='halves',dt=.4,
        substeps=40,burn_in=20000,**common)
    tasks['torus'] = Dynamics(system='torus',layout='thirds',dt=.04,**common)
    for system in ('local','hierarchical'):
        tasks[system] = Dynamics(system=system,layout='patches',grid=(4,4),burn_in=1000,**common)
    tasks['lorenz_rgb_rotated'] = replace(tasks['lorenz'],layout='rgb',class_rotations='uniform',rotation_seed=2026)
    tasks['sinusoid_embedded_rotated'] = Dynamics(frequencies=(.5,.5),phases=(0.,np.pi/2),
        embed_3d=True,layout='rgb',class_rotations='uniform',rotation_seed=2026,**common)
    if layout_mode == 'rgb':
        for name, cfg in tasks.items():
            if cfg.is_coupled or cfg.dimensions == 1 or cfg.layout == 'rgb':
                continue
            options = dict(layout='rgb')
            if cfg.dimensions == 2:
                options.update(embed_3d=True, rotation=PLANAR_RGB_ROTATION)
            tasks[name] = replace(cfg, **options)
    return tasks


def make_data(images, labels, config, seed):
    if config.system == 'sinusoid':
        rng = np.random.default_rng(seed)
        frames = np.concatenate([generate(x[None], y[None], replace(config,
            phases=tuple(p+float(shift) for p in config.phases))).frames
            for x,y,shift in zip(images,labels,rng.uniform(0,2*np.pi,len(images)))])
    else:
        frames = generate(images, labels, config, seed=seed).frames
    # Common 3-channel CNN: grayscale tasks are replicated, with MSE averaged
    # over channels so this does not alter their metric weighting.
    return np.repeat(frames,3,axis=2) if frames.shape[2]==1 else frames


EVAL_HORIZONS = (1, 25, 50, 100, 150, 200, 250)
DISPLAY_TASKS = ('sinusoid_1d', 'rossler_periodic', 'vanderpol_relaxation', 'sinusoid_3d', 'lorenz')


def image_metrics(prediction, target, template, horizons=EVAL_HORIZONS):
    error = (np.asarray(prediction)-target)**2
    mask = (template > .05)[:,None,None,:,:]
    result = {}
    for h in horizons:
        prefix = error[:,:h]
        result[str(h)] = dict(pixel_mse=float(prefix.mean()),
            foreground_mse=float((prefix*mask).sum()/(mask.sum()*h*error.shape[2])),
            endpoint_mse=float(error[:,h-1].mean()))
    return result


def source_hashes():
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted([*Path('baselines').glob('*.py'), *Path('src').rglob('*.py')])}


def reusable_record(previous, current, task, architecture):
    """Reuse only identical scientific configurations and implementation sources."""
    keys = ('seed','train_indices','test_indices','context','horizons','train_horizons',
            'batch_size','train_samples','test_samples','joint_steps','model','optimizer',
            'initialization','objective','reconstruction_weight','teacher_forcing',
            'gradient_truncation','trajectory_seeds','batch_seed','versions','devices')
    if any(previous.get(k) != current.get(k) for k in keys):
        return None
    for field in ('task_configs','evaluation_task_configs'):
        old = previous.get(field,{}).get(task)
        new = json.loads(json.dumps(current.get(field,{}).get(task)))
        if old != new:
            return None
    for path,digest in current['source_sha256'].items():
        if path.startswith('src/') or path in ('baselines/models.py','baselines/training.py'):
            if previous.get('source_sha256',{}).get(path) != digest:
                return None
    return previous.get('results',{}).get(task,{}).get('models',{}).get(architecture)


def main(single=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='data')
    parser.add_argument('--output', type=Path, default=Path('runs/rgb-context25-h25-100-eval250'))
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--layout-mode', choices=('rgb','striped'), default='rgb')
    parser.add_argument('--reuse-run', type=Path, help='Reuse verified identical completed configurations')
    parser.add_argument('--train-samples', type=int, default=256)
    parser.add_argument('--test-samples', type=int, default=64)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--train-horizons', nargs='+', type=int, default=list(TRAIN_HORIZONS))
    parser.add_argument('--context', type=int, default=25)
    parser.add_argument('--eval-horizons', nargs='+', type=int, default=list(EVAL_HORIZONS))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--tasks', '--task', nargs='+', choices=task_configs(),
                        default=['lorenz'] if single else list(DISPLAY_TASKS))
    parser.add_argument('--architectures', '--architecture', nargs='+', choices=ARCHITECTURES,
                        default=['transformer'] if single else list(ARCHITECTURES))
    args = parser.parse_args()
    if (min(args.train_samples, args.test_samples, args.steps, args.batch_size, args.context) < 1
            or args.seed < 0 or min(args.train_horizons) < 1 or min(args.eval_horizons) < 1
            or len(set(args.train_horizons)) != len(args.train_horizons)):
        parser.error('positive sizes/steps/context, unique positive horizons, nonnegative seed required')
    args.eval_horizons = sorted(set(args.eval_horizons))
    if max(args.eval_horizons) < max(args.train_horizons):
        parser.error('evaluation must reach the maximum training horizon')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('output must be empty; preserve prior runs')
    args.output.mkdir(parents=True, exist_ok=True)
    configs = task_configs(args.layout_mode)
    if args.tasks:
        configs = {name: configs[name] for name in args.tasks}
    configs = {name: replace(cfg, frames=args.context+max(args.train_horizons))
               for name,cfg in configs.items()}
    images, labels = load_mnist(args.root, download=args.download)
    test_images, test_labels = load_mnist(args.root, train=False, download=args.download)
    if args.train_samples > len(images) or args.test_samples > len(test_images):
        parser.error('sample count exceeds MNIST split')
    rng = np.random.default_rng(args.seed)
    train_ids = rng.permutation(len(images))[:args.train_samples]
    test_ids = rng.permutation(len(test_images))[:args.test_samples]
    model_config = dict(channels=3, width=32, layers=2, latent_dim=32)
    metadata = dict(protocol='cnn-joint-rgb-context25-h25-100-v4', layout_mode=args.layout_mode, seed=args.seed,
        train_indices=train_ids.tolist(), test_indices=test_ids.tolist(), context=args.context,
        horizons=args.eval_horizons, train_horizons=args.train_horizons,
        horizon_sampling='uniform over train_horizons, independently per update',
        batch_size=args.batch_size, train_samples=args.train_samples, test_samples=args.test_samples,
        joint_steps=args.steps, model=model_config, architectures=args.architectures,
        optimizer='Adam 0.001, global gradient clipping 1.0',
        initialization='from scratch, identical initial CNN weights across families; separate joint optimization',
        objective='mean autoregressive future pixel MSE + mean context reconstruction pixel MSE',
        reconstruction_weight=1.0, teacher_forcing=False, gradient_truncation=False,
        trajectory_seeds={'train':args.seed+100, 'test':args.seed+101}, batch_seed=args.seed+200,
        task_configs={k:v.to_dict() for k,v in configs.items()},
        evaluation_task_configs={k:replace(v,frames=args.context+max(args.eval_horizons)).to_dict() for k,v in configs.items()},
        versions=dict(jax=jax.__version__, numpy=np.__version__, optax=optax.__version__, python=platform.python_version()),
        devices=[str(d) for d in jax.devices()], source_sha256=source_hashes(), results={})
    with ZipFile(args.output/'source.zip', 'w', ZIP_DEFLATED) as archive:
        for name in metadata['source_sha256']:
            archive.write(name)
    previous = None
    if args.reuse_run:
        previous = json.loads((args.reuse_run/'results.json').read_text())
        shutil.copy2(args.reuse_run/'source.zip', args.output/'reuse-source.zip')
        shutil.copy2(args.reuse_run/'results.json', args.output/'reuse-results.json')
    started = time.monotonic()
    def save_results():
        metadata['elapsed_seconds'] = time.monotonic() - started
        temporary = args.output/'results.tmp'
        temporary.write_text(json.dumps(metadata, indent=2)+'\n')
        temporary.replace(args.output/'results.json')
    save_results()
    optimizer = make_optimizer()
    step_fn = make_train_step(optimizer)
    forecast = jax.jit(lambda p,x: rollout(p,x,max(args.eval_horizons))[0])
    reconstruct = jax.jit(lambda p,x: decode(p,encode(p,x)))
    for name, cfg in configs.items():
        train = make_data(images[train_ids], labels[train_ids], cfg, args.seed+100)
        test = make_data(test_images[test_ids], test_labels[test_ids], replace(cfg,frames=args.context+max(args.eval_horizons)), args.seed+101)
        np.savez_compressed(args.output/(name+'_data.npz'), train=train, test=test)
        target = test[:,args.context:]
        result = dict(models={})
        metadata['results'][name] = result
        for architecture in args.architectures:
            reused = reusable_record(previous,metadata,name,architecture) if previous else None
            if reused is not None:
                # Verify cached pixel arrays too, not just configuration metadata.
                with np.load(args.reuse_run/(name+'_data.npz')) as old_data:
                    np.testing.assert_array_equal(train,old_data['train'])
                    np.testing.assert_array_equal(test,old_data['test'])
                shutil.copytree(args.reuse_run/name/architecture, args.output/name/architecture)
                result['models'][architecture] = dict(reused, reused_from=str(args.reuse_run))
                print('REUSED',name,architecture,flush=True)
                save_results()
                continue
            initial = init_model(jax.random.key(args.seed), architecture=architecture, **model_config)
            model_start = time.monotonic()
            params, training = train_model(initial, train, steps=args.steps, batch_size=args.batch_size,
                context=args.context, horizons=tuple(args.train_horizons), seed=args.seed+200, optimizer=optimizer,
                step_fn=step_fn, prefix=name+' '+architecture)
            predictions, reconstructions = [], []
            for batch in np.array_split(test, max(1,len(test)//8)):
                batch = jnp.asarray(batch)
                predictions.append(np.asarray(forecast(params,batch[:,:args.context])))
                reconstructions.append(np.asarray(reconstruct(params,batch[:,args.context:])))
            predicted = np.concatenate(predictions)
            reconstruction = np.concatenate(reconstructions)
            if not all(np.isfinite(x).all() for x in (predicted,reconstruction)):
                raise ValueError('nonfinite evaluation outputs')
            changes = {branch: float(np.sqrt(sum(np.sum((np.asarray(a)-np.asarray(b))**2)
                for a,b in zip(jax.tree_util.tree_leaves(initial[branch]),
                               jax.tree_util.tree_leaves(params[branch])))))
                for branch in ('encoder','predictor','next','decoder')}
            directory = args.output/name/architecture
            save_checkpoint(directory, params, dict(architecture=architecture, **model_config))
            (directory/'training.json').write_text(json.dumps(training,indent=2)+'\n')
            result['models'][architecture] = dict(parameters=parameter_count(params),
                final_train_loss=training['history'][-1]['loss'],
                horizon_counts=training['horizon_counts'], parameter_change_l2=changes,
                elapsed_seconds=time.monotonic()-model_start,
                metrics=image_metrics(predicted,target,test_images[test_ids],args.eval_horizons),
                reconstruction=image_metrics(reconstruction,target,test_images[test_ids],args.eval_horizons))
            np.savez_compressed(directory/'preview.npz', context=test[:4,:args.context], truth=target[:4],
                prediction=predicted[:4], reconstruction=reconstruction[:4])
            print('EVALUATED', name, architecture, 'MSE@'+str(max(args.eval_horizons)),
                  result['models'][architecture]['metrics'][str(max(args.eval_horizons))]['pixel_mse'],flush=True)
            save_results()
    print('Saved',args.output/'results.json',flush=True)

if __name__ == '__main__':
    main()
