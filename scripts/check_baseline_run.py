"""Audit a completed joint-training run and reproduce one task's evaluation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import jax
import jax.numpy as jnp
import numpy as np
from baselines.models import init_model, rollout
from baselines.train import load_checkpoint
from baselines.benchmark import EVAL_HORIZONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--previous-run',type=Path)
    parser.add_argument('--reproduce-task',default='lorenz')
    args = parser.parse_args()
    metadata = json.loads((args.run/'results.json').read_text())
    assert metadata['train_horizons'] == list(range(25,101))
    assert metadata['horizons'] == list(EVAL_HORIZONS)
    assert metadata['teacher_forcing'] is False and metadata['gradient_truncation'] is False
    assert set(metadata['results']) == set(metadata['task_configs'])
    assert metadata['context'] == 25
    context = metadata['context']
    max_train = max(metadata['train_horizons'])
    forecast_length = max(metadata['horizons'])
    with ZipFile(args.run/'source.zip') as source:
        for name,digest in metadata['source_sha256'].items():
            assert hashlib.sha256(source.read(name)).hexdigest() == digest,name
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest,name
    previous_metadata = json.loads((args.previous_run/'results.json').read_text()) if args.previous_run else None
    compared_tasks = []
    if (args.run/'reuse-results.json').exists():
        reuse_metadata = json.loads((args.run/'reuse-results.json').read_text())
        with ZipFile(args.run/'reuse-source.zip') as archive:
            for name,digest in reuse_metadata['source_sha256'].items():
                assert hashlib.sha256(archive.read(name)).hexdigest() == digest
    else:
        reuse_metadata = None
    reference_history = None
    count = 0
    for task,result in metadata['results'].items():
        assert set(result['models']) == set(metadata['architectures'])
        with np.load(args.run/(task+'_data.npz')) as data:
            train,test = data['train'],data['test']
        assert train.shape == (metadata['train_samples'],context+max_train,3,28,28)
        assert test.shape == (metadata['test_samples'],context+forecast_length,3,28,28)
        if previous_metadata and previous_metadata['task_configs'].get(task)==metadata['task_configs'][task]:
            with np.load(args.previous_run/(task+'_data.npz')) as old:
                np.testing.assert_array_equal(train,old['train'])
                length=min(test.shape[1],old['test'].shape[1])
                np.testing.assert_allclose(test[:,:length],old['test'][:,:length],rtol=0,atol=1e-6)
            compared_tasks.append(task)
        for model,record in result['models'].items():
            if 'reused_from' in record:
                assert reuse_metadata is not None
                original = reuse_metadata['results'][task]['models'][model]
                assert {k:v for k,v in record.items() if k!='reused_from'} == original
            path = args.run/task/model
            p = load_checkpoint(path)
            initial = init_model(jax.random.key(metadata['seed']),architecture=model,**metadata['model'])
            training = json.loads((path/'training.json').read_text())
            horizons = [r['horizon'] for r in training['history']]
            assert len(horizons) == metadata['joint_steps']
            assert set(horizons) == set(metadata['train_horizons'])
            assert {str(k):v for k,v in Counter(horizons).items()} == record['horizon_counts']
            if reference_history is None: reference_history = horizons
            assert reference_history == horizons
            for branch in ('encoder','decoder','predictor','next'):
                change = np.sqrt(sum(np.sum((np.asarray(a)-np.asarray(b))**2)
                    for a,b in zip(jax.tree_util.tree_leaves(initial[branch]),jax.tree_util.tree_leaves(p[branch]))))
                assert change > 0
                np.testing.assert_allclose(change,record['parameter_change_l2'][branch],rtol=1e-5)
            for field in ('metrics','reconstruction'):
                assert set(record[field]) == {str(h) for h in EVAL_HORIZONS}
                assert all(np.isfinite(v) and v>=0 for entry in record[field].values() for v in entry.values())
            with np.load(path/'preview.npz') as preview:
                assert preview['prediction'].shape == (4,forecast_length,3,28,28)
                np.testing.assert_array_equal(preview['context'],test[:4,:context])
                np.testing.assert_array_equal(preview['truth'],test[:4,context:])
            count+=1
        print('Verified',task,flush=True)
    reproduced = {}
    if args.reproduce_task in metadata['results']:
        task = args.reproduce_task
        with np.load(args.run/(task+'_data.npz')) as data: test = data['test']
        fn = jax.jit(lambda p,x:rollout(p,x,forecast_length)[0])
        for model,record in metadata['results'][task]['models'].items():
            p = load_checkpoint(args.run/task/model)
            predicted = np.concatenate([np.asarray(fn(p,jnp.asarray(batch[:,:context])))
                for batch in np.array_split(test,max(1,len(test)//8))])
            for h in EVAL_HORIZONS:
                mse = np.mean((predicted[:,:h]-test[:,context:context+h])**2)
                np.testing.assert_allclose(mse,record['metrics'][str(h)]['pixel_mse'],rtol=2e-5,atol=1e-7)
            # Check the README's extrapolation-only metric against actual tail pixels.
            tail = (forecast_length*record['metrics'][str(forecast_length)]['pixel_mse']-max_train*record['metrics'][str(max_train)]['pixel_mse'])/(forecast_length-max_train)
            np.testing.assert_allclose(tail,np.mean((predicted[:,max_train:]-test[:,context+max_train:])**2),rtol=2e-5,atol=1e-7)
            for lo,hi in ((50,100),(100,150),(150,200),(200,250)):
                window=(hi*record['metrics'][str(hi)]['pixel_mse']-lo*record['metrics'][str(lo)]['pixel_mse'])/(hi-lo)
                np.testing.assert_allclose(window,np.mean((predicted[:,lo:hi]-test[:,context+lo:context+hi])**2),rtol=2e-5,atol=1e-7)
            reproduced[model] = True
    report = dict(checkpoints_verified=count,matched_horizon_schedules=True,
        all_parameter_branches_updated=True,source_hashes_verified=True,
        previous_data_compared_tasks=compared_tasks,
        reproduced_task=args.reproduce_task,reproduced_models=reproduced)
    (args.run/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
