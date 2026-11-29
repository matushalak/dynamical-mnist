"""Animate saved truth/model frames with the corresponding colored true trajectory.

PYTHONPATH=src python scripts/plot_baseline_rollouts.py runs/rgb-context25-h25-100-eval250 --root data
"""
from dataclasses import replace
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image
from dynamical_mnist import Dynamics, generate, load_mnist

TASKS = {
    'sinusoid_1d': 'Sinusoid 1D · intensity',
    'rossler_periodic': 'Rössler · period 1',
    'vanderpol_relaxation': 'Van der Pol · relaxation',
    'sinusoid_3d': 'Sinusoids 3D',
    'lorenz': 'Lorenz',
}
BACKGROUND = '#f6f8fb'
INK = '#1b263b'
MUTED = '#596779'


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def regenerate(metadata, task, images, labels, sample):
    """Regenerate the selected example, preserving its original RNG prefix."""
    ids = metadata['test_indices'][:sample+1]
    config = Dynamics(**metadata['evaluation_task_configs'][task])
    seed = metadata['trajectory_seeds']['test']
    if config.system == 'sinusoid':
        shifts = np.random.default_rng(seed).uniform(0,2*np.pi,len(ids))
        config = replace(config,phases=tuple(p+float(shifts[sample]) for p in config.phases))
        seq = generate(images[ids[sample]:ids[sample]+1],labels[ids[sample]:ids[sample]+1],config)
        index = 0
    else:
        seq = generate(images[ids],labels[ids],config,seed=seed)
        index = sample
    return seq,index,config


def verify_labels(fig):
    fig.canvas.draw()
    boxes=[(t.get_text(),t.get_window_extent().expanded(1.02,1.05)) for t in fig.texts]
    for i,(text,box) in enumerate(boxes):
        if not fig.bbox.contains(box.x0,box.y0) or not fig.bbox.contains(box.x1,box.y1):
            raise ValueError('Text outside canvas: '+text)
        for other,otherbox in boxes[i+1:]:
            if box.overlaps(otherbox):raise ValueError('Overlapping text: '+text+' / '+other)


def prepare(task, run, metadata, images, labels, sample):
    previews={}
    for model in ('mlp','transformer','mamba'):
        with np.load(run/task/model/'preview.npz') as saved:
            if sample>=len(saved['truth']):raise ValueError('sample exceeds saved previews')
            previews[model]={k:saved[k][sample] for k in ('context','truth','prediction')}
    reference=previews['mlp']
    truth=np.concatenate((reference['context'],reference['truth']))
    for record in previews.values():
        np.testing.assert_array_equal(record['context'],reference['context'])
        np.testing.assert_array_equal(record['truth'],reference['truth'])
    seq,index,config=regenerate(metadata,task,images,labels,sample)
    regenerated=seq.frames[index]
    if regenerated.shape[1]==1:regenerated=np.repeat(regenerated,3,axis=1)
    np.testing.assert_allclose(regenerated,truth,rtol=0,atol=1e-6)
    states=seq.states[index]
    template_index=metadata['test_indices'][sample]
    colors=seq.gains[index]*images[template_index].max()
    if colors.shape[-1]==1:colors=np.repeat(colors,3,axis=-1)
    colors=np.clip(colors,0,1)
    peak=np.unravel_index(np.argmax(images[template_index]),images[template_index].shape)
    np.testing.assert_allclose(colors,truth[:,:,peak[0],peak[1]],rtol=0,atol=1e-6)
    series=[truth]+[np.concatenate((previews[m]['context'],previews[m]['prediction']))
                   for m in ('mlp','transformer','mamba')]
    record=dict(template_index=template_index,label=int(labels[template_index]),sample=sample,
        config=config.to_dict(),trajectory_seed=metadata['trajectory_seeds']['test'],
        states_sha256=digest(states),colors_sha256=digest(colors),truth_sha256=digest(truth),
        prediction_sha256={m:digest(previews[m]['prediction']) for m in previews})
    return series,states,seq.times,colors,record


def render_grid(tasks, run, output, metadata, images, labels, sample):
    if len(tasks)!=5 or set(tasks)!=set(TASKS):
        raise ValueError('the combined figure requires each of the five selected tasks once')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.weight':'normal',
                         'axes.titleweight':'bold','axes.labelweight':'normal'})
    fig=plt.figure(figsize=(14,12.5),dpi=100,facecolor=BACKGROUND)
    fig.text(.55,.986,'Truth and autoregressive rollouts',ha='center',va='top',
             fontsize=21,fontweight='bold',color=INK)
    status=fig.text(.55,.953,'',ha='center',va='top',fontsize=12,color=MUTED)
    row_centers=(.795,.625,.455,.285)
    for label,y in zip(('Ground-truth\nRGB','MLP','Transformer','Mamba','Ground-truth\ndynamics'),
                       (*row_centers,.12)):
        fig.text(.118,y,label,ha='right',va='center',fontsize=13,fontweight='bold',color=INK)
    image_artists=[];traces=[];records={}
    for col,task in enumerate(tasks):
        title=TASKS[task].replace(' · ','\n')
        center=.22+col*.17
        fig.text(center,.92,title,ha='center',va='top',fontsize=13,fontweight='bold',color=INK)
        series,states,times,colors,record=prepare(task,run,metadata,images,labels,sample)
        records[task]=record
        for y,values in zip(row_centers,series):
            ax=fig.add_axes([center-.07,y-.0784,.14,.1568]);ax.set_axis_off()
            artist=ax.imshow(values[0].transpose(1,2,0),vmin=0,vmax=1,interpolation='nearest')
            image_artists.append((artist,values))
        one=states.shape[-1]==1
        points=np.column_stack((times,states[:,0])) if one else states
        is3d=points.shape[-1]==3
        if is3d:
            ax=fig.add_axes([center-.08,.047,.16,.151],projection='3d')
            ax.view_init(24,-58);ax.set_box_aspect((1,1,.75),zoom=1.15)
            ax.set_axis_off()
        else:
            ax=fig.add_axes([center-.07,.061,.14,.124])
            ax.set_xticks([]);ax.set_yticks([])
            ax.spines[['top','right']].set_visible(False)
            ax.spines[['left','bottom']].set_color('#b6bfcb')
            ax.set_xlabel('time' if one else 'x',fontsize=9,labelpad=3,color=MUTED)
            ax.set_ylabel('signal' if one else 'y',fontsize=9,labelpad=3,color=MUTED)
            if not one:ax.set_aspect(np.ptp(points[:,0])/np.ptp(points[:,1]),adjustable='box')
        ax.set_facecolor(BACKGROUND)
        ax.plot(*points.T,color='#c8d0db',lw=1.1,zorder=1)
        segments=np.stack((points[:-1],points[1:]),axis=1)
        outline=LineCollection([],linewidths=4,color='#768190') if one else None
        if outline is not None:ax.add_collection(outline)
        collection=(Line3DCollection if is3d else LineCollection)([],linewidths=2.6)
        ax.add_collection(collection)
        marker,=ax.plot(*[[v] for v in points[0]],'o',ms=5,mec=INK,mew=.7,zorder=10)
        for d in range(points.shape[-1]):
            low,high=float(points[:,d].min()),float(points[:,d].max())
            pad=max((high-low)*.12,.03)
            getattr(ax,'set_'+'xyz'[d]+'lim')(low-pad,high+pad)
        traces.append((points,segments,colors,collection,outline,marker,is3d))
    fig.text(.55,.018,'Trajectory color = induced true RGB · fades to gray over 25 frames · loops restart',
             ha='center',va='top',fontsize=10,color=MUTED)
    length=image_artists[0][1].shape[0]
    assert all(len(values)==length for _,values in image_artists)
    context=metadata['context'];max_train=max(metadata['train_horizons'])
    forecast_length=length-context
    fade_frames=25
    gray=np.array(matplotlib.colors.to_rgb('#c8d0db'))
    frames=[]
    for t in range(length):
        if t<context:
            status.set_text(f'Observed context · {t+1}/{context}');status.set_color(MUTED)
        else:
            h=t-context+1
            status.set_text(f'Autoregressive rollout · +{h}/{forecast_length}'+(' · beyond training horizon' if h>max_train else ''))
            status.set_color('#a24d10' if h>max_train else MUTED)
        for artist,values in image_artists:artist.set_data(values[t].transpose(1,2,0))
        for points,segments,colors,collection,outline,marker,is3d in traces:
            start=max(0,t-fade_frames)
            recent=segments[start:t]
            # Old passes return to the gray base path; the newest pass is drawn last.
            strength=np.maximum(0,1-(t-np.arange(start+1,t+1))/fade_frames)[:,None]
            faded=gray+(colors[start+1:t+1]-gray)*strength
            if outline is not None:
                outline.set_segments(recent)
                outline.set_color(gray+(np.array(matplotlib.colors.to_rgb('#768190'))-gray)*strength)
            collection.set_segments(recent);collection.set_color(faded)
            marker.set_data([points[t,0]],[points[t,1]])
            if is3d:marker.set_3d_properties([points[t,2]])
            marker.set_markerfacecolor(colors[t])
        if t in (0,context,context+max_train,length-1):verify_labels(fig)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()))
    strip=Image.new('RGB',(350,313*len(frames[::9])))
    for i,frame in enumerate(frames[::9]):strip.paste(frame.resize((350,313)),(0,i*313))
    palette=strip.quantize(colors=256)
    encoded=[frame.quantize(palette=palette,dither=Image.Dither.NONE) for frame in frames]
    durations=[80]*length;durations[context-1]=500;durations[-1]=800
    target=output/'rollouts.gif'
    encoded[0].save(target,save_all=True,append_images=encoded[1:],duration=durations,
                    loop=0,optimize=False,disposal=2)
    poster_horizon=min(forecast_length, max_train*3//2)
    frames[context+poster_horizon-1].save(output/'rollouts.png')
    plt.close(fig)
    print('Saved',target,flush=True)
    return dict(tasks=records,frames=length,context_frames=context,predicted_frames=forecast_length,fade_frames=fade_frames,poster_horizon=poster_horizon,
        column_order=tasks,row_order=['Ground-truth RGB','MLP','Transformer','Mamba','Ground-truth dynamics'],
        colors='actual RGB at each fixed template brightest pixel; grayscale repeated for 1D',
        gif_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),durations_ms=durations)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--root',default='data')
    parser.add_argument('--tasks',nargs='+',choices=TASKS,default=list(TASKS))
    parser.add_argument('--sample',type=int,default=0)
    parser.add_argument('--output',type=Path,default=Path('docs/baselines'))
    args=parser.parse_args()
    if args.sample<0:parser.error('sample must be nonnegative')
    metadata=json.loads((args.run/'results.json').read_text())
    images,labels=load_mnist(args.root,train=False)
    args.output.mkdir(parents=True,exist_ok=True)
    records=render_grid(args.tasks,args.run,args.output,metadata,images,labels,args.sample)
    manifest=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  run_results_sha256=hashlib.sha256((args.run/'results.json').read_bytes()).hexdigest(),
                  **records)
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()
