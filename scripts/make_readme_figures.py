"""Build the four compact README figures from actual generated sequences.

Run with the viz extra installed: python scripts/make_readme_figures.py --root data
The separate manifest records configurations, initial states and sampled frames.
"""
from pathlib import Path
from dataclasses import replace
import argparse
import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw
from make_gifs import BACKGROUND, INK, MUTED, _font, _center_text, _pixels, save_gif
from make_gifs import specifications as basic_specs
from make_extended_gifs import specifications as extended_specs
from matplotlib import pyplot as plt
from dynamical_mnist import Dynamics, generate, load_mnist

plt.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "normal",
                     "axes.titleweight": "bold", "axes.labelweight": "normal",
                     "legend.fontsize": 10})
N = 120

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def trace(ax, values, title):
    ax.set_facecolor(np.array(BACKGROUND)/255)
    three = values.shape[1] == 3
    ax.plot(*values.T, color='#bdc8d3', lw=.8)
    line, = ax.plot(*[[] for _ in range(values.shape[1])], color='#225ca5', lw=1.8)
    point, = ax.plot(*[[] for _ in range(values.shape[1])], 'o', color='#e28425', ms=4)
    ax.set_title(title, fontsize=11, color='#1b263b', pad=5)
    if three:
        ax.set_box_aspect((1,1,1)); ax.view_init(24,-58)
        ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
    else:
        ax.set_xticks([]);ax.set_yticks([]);ax.spines[['top','right']].set_visible(False)
        ax.set_aspect('equal',adjustable='box')
    def update(t):
        start=max(0,t-22)
        line.set_data(values[start:t+1,0],values[start:t+1,1])
        point.set_data(values[t:t+1,0],values[t:t+1,1])
        if three:
            line.set_3d_properties(values[start:t+1,2]);point.set_3d_properties(values[t:t+1,2])
    return update

def capture(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy())

def verify_text_layout(fig):
    """Fail rendering if figure labels overlap or leave the canvas."""
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    boxes=[(text.get_text(),text.get_window_extent(renderer).expanded(1.02,1.12))
           for text in fig.texts if text.get_text()]
    for i,(name,box) in enumerate(boxes):
        if not fig.bbox.contains(box.x0,box.y0) or not fig.bbox.contains(box.x1,box.y1):
            raise ValueError(f'Text leaves canvas: {name}')
        for other,other_box in boxes[i+1:]:
            if box.overlaps(other_box):
                raise ValueError(f'Overlapping labels: {name} / {other}')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True)
    parser.add_argument('--output',type=Path,default=Path('docs/overview'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    images,labels=load_mnist(args.root,train=False,download=False)
    index=int(np.flatnonzero(labels==8)[0])
    records={}
    def make(name,cfg,initial=None,indices=None):
        ids=[index] if indices is None else indices
        ic=None if initial is None else np.tile(np.asarray(initial,np.float32),(len(ids),1))
        seq=generate(images[ids],labels[ids],cfg,seed=7,initial_state=ic)
        records[name]={'config':cfg.to_dict(),'seed':7,'template_indices':ids,
                       'initial_state':None if ic is None else ic.tolist(),
                       'states_sha256':digest(seq.states),'observations_sha256':digest(seq.observations),
                       'frames_sha256':digest(seq.frames)}
        return seq
    def save(name,frames):
        save_gif(frames,args.output/(name+'.gif'))
        frames[len(frames)//2].save(args.output/(name+'.png'))
        print('Saved',name,flush=True)
    titles=['Sinusoid · 1D','Sin / cos · 2D','Sinusoids · 3D','Rössler · period 1',
            'Rössler · period 2','Rössler · period 4','Rössler · chaotic regime','Lorenz',
            'Van der Pol · smooth','Van der Pol · relaxation','FitzHugh–Nagumo','Torus']
    specs=[s for s in basic_specs() if s[0] not in ('local','hierarchical')]
    specs += [s[:4] for s in extended_specs()]
    fig=plt.figure(figsize=(12,8.5),dpi=100,facecolor=np.array(BACKGROUND)/255)
    updates=[]; sample_indices={}
    for k,((name,_,cfg,ic),title) in enumerate(zip(specs,titles)):
        seq=make('systems/'+name,cfg,ic)
        samples=np.linspace(0,cfg.frames-1,N).astype(int);sample_indices[name]=samples.tolist()
        values=seq.states[0]
        if values.shape[1]==1:values=np.column_stack((seq.times,values[:,0]))
        ax=fig.add_subplot(3,4,k+1,projection='3d' if values.shape[1]==3 else None)
        update=trace(ax,values,title)
        updates.append(lambda t, update=update, samples=samples: update(samples[t]))
        if cfg.dimensions==1:ax.set_aspect('auto');ax.set_xlabel('time',fontsize=9)
    fig.subplots_adjust(left=.04,right=.97,top=.89,bottom=.06,hspace=.32,wspace=.16)
    fig.text(.5,.985,'Choose your dynamics',ha='center',va='top',fontsize=19,fontweight='bold',color='#1b263b')
    fig.text(.5,.015,'Generating coordinates · independent time scales · loops replay the shown windows',ha='center',fontsize=10,color='#596779')
    frames=[]
    for t in range(N):
        for update in updates:update(t)
        frames.append(capture(fig))
    save('systems',frames);plt.close(fig)
    records['system_grid_sampling']=sample_indices
    # First four tiles use aligned sinusoidal coordinates; coupling is a separate system.
    modes=[]
    for layout in ('global','halves','thirds','rgb'):
        dims={'global':1,'halves':2,'thirds':3,'rgb':3}[layout]
        cfg=Dynamics(layout=layout,frames=N,dt=.04,frequencies=(.5,.75,1.)[:dims],phases=(0.,np.pi/2,np.pi/4)[:dims])
        modes.append(make('modes/'+layout,cfg))
    modes.append(make('modes/local',Dynamics(system='local',grid=(4,4),frames=N,burn_in=1000)))
    frames=[]
    for t in range(N):
        im=Image.new('RGB',(1200,330),BACKGROUND);draw=ImageDraw.Draw(im)
        _center_text(draw,600,14,'Choose how the image changes',_font(22,True))
        for k,(label,sub,seq) in enumerate(zip(['Global','Halves','Thirds','RGB','Local coupling'],
            ['one signal','two horizontal bands','three horizontal bands','three color channels','4 × 4 patches'],modes)):
            x=k*240
            _center_text(draw,x+120,62,label,_font(17,True))
            im.paste(_pixels(seq.frames[0,t]),(x+36,96))
            _center_text(draw,x+120,282,sub,_font(12),MUTED)
        frames.append(im)
    save('modes',frames)
    # One shared Lorenz trajectory, three fixed class orientations, both image layouts.
    ids=[int(np.flatnonzero(labels==d)[0]) for d in (0,3,8)]
    cfg=Dynamics(system='lorenz',layout='thirds',frames=2*N,dt=.03,substeps=3,burn_in=1000,
                 class_rotations='uniform',rotation_seed=2026)
    seq=make('lorenz/thirds',cfg,[1.,1.,20.],ids)
    rgb=make('lorenz/rgb',replace(cfg,layout='rgb'),[1.,1.,20.],ids)
    np.testing.assert_array_equal(seq.states,rgb.states)
    np.testing.assert_array_equal(seq.gains,rgb.gains)
    for i in (1,2):np.testing.assert_array_equal(seq.states[0],seq.states[i])
    fig=plt.figure(figsize=(12,8),dpi=100,facecolor=np.array(BACKGROUND)/255)
    # Explicit figure-level title baselines avoid different 2D/3D title placement.
    ax=fig.add_axes([.025,.32,.24,.36],projection='3d')
    updates=[trace(ax,seq.states[0],'')]
    fig.text(.145,.70,'Shared Lorenz trajectory',ha='center',fontsize=11,fontweight='bold',color='#1b263b')
    artists=[]
    columns=((.31,.19,'Horizontal thirds',seq.frames),(.52,.19,'RGB',rgb.frames))
    for i,digit in enumerate((0,3,8)):
        y=.66-i*.285
        for x,width,title,frameset in columns:
            a=fig.add_axes([x,y,width,.22]);a.set_axis_off()
            fig.text(x+width/2,y+.24,f'Digit {digit} · {title}',ha='center',va='bottom',
                     fontsize=11,fontweight='bold',color='#1b263b')
            pixels=frameset[i,0,0] if frameset.shape[2]==1 else np.moveaxis(frameset[i,0],0,-1)
            artist=a.imshow(pixels,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            artists.append((artist,frameset,i))
        a=fig.add_axes([.75,y,.22,.22],projection='3d')
        updates.append(trace(a,seq.observations[i],''))
        fig.text(.86,y+.24,f'Digit {digit} coordinates',ha='center',va='bottom',
                 fontsize=11,fontweight='bold',color='#1b263b')
    fig.text(.5,.985,'One system, different class orientations',ha='center',va='top',fontsize=19,fontweight='bold',color='#1b263b')
    fig.text(.5,.025,'Fixed digit templates · shared dynamics · identical gains for thirds and RGB',ha='center',fontsize=11,color='#596779')
    verify_text_layout(fig)
    frames=[]
    for t in range(N):
        for update in updates:update(2*t)
        for artist,values,i in artists:artist.set_data(values[i,2*t,0] if values.shape[2]==1 else np.moveaxis(values[i,2*t],0,-1))
        frames.append(capture(fig))
    save('lorenz_classes',frames);plt.close(fig)
    # Compare planes with full 3D coordinate frames: no heatmap, same camera per class.
    planar=Dynamics(frequencies=(.5,.5),phases=(0.,np.pi/2),frames=2*N,dt=2/(2*N-1),
                    embed_3d=True,class_rotations='uniform',rotation_seed=2026)
    spatial=replace(cfg,layout='rgb')
    all_ids=[int(np.flatnonzero(labels==d)[0]) for d in range(10)]
    planar_seq=make('separation/planar',planar,indices=all_ids)
    spatial_seq=make('separation/spatial',spatial,[1.,1.,20.],all_ids)
    fig=plt.figure(figsize=(10,6.2),dpi=100,facecolor=np.array(BACKGROUND)/255)
    updates=[]
    for row,config in enumerate((planar,spatial)):
        for digit in range(10):
            col=digit%5; subrow=digit//5
            y=((.72,.51),(.24,.04))[row][subrow]
            ax=fig.add_axes([.005+col*.20,y,.19,.17],projection='3d')
            r=np.array(config.class_rotations[digit])
            if row==0:
                values=planar_seq.observations[digit]
                values=values/np.linalg.norm(planar_seq.observations[0],axis=1).max()
                n=r[:,2]
                ax.plot(*np.column_stack((-.75*n,.75*n)),color='#339878',lw=1)
            else:
                values=spatial_seq.observations[digit]
                values=values/np.linalg.norm(spatial_seq.observations[0],axis=1).max()
                for k,color in enumerate(('#225ca5','#e28425','#339878')):
                    v=.38*r[:,k]
                    ax.quiver(0,0,0,*v,color=color,arrow_length_ratio=.18,linewidth=1.2)
            updates.append(trace(ax,values,''))
            ax.set(xlim=(-1.05,1.05),ylim=(-1.05,1.05),zlim=(-1.05,1.05))
            ax.set_axis_off()
            ax.set_box_aspect((1,1,1),zoom=1.3)
            fig.text(.10+col*.20,y+.18,f'Digit {digit}',ha='center',va='bottom',fontsize=10,fontweight='bold',color='#1b263b')
    fig.text(.5,.985,'2D · sin/cos planes · minimum separation 46.67°',ha='center',va='top',fontsize=16,fontweight='bold')
    fig.text(.5,.495,'3D · Lorenz orientations · minimum separation 128.52°',ha='center',va='top',fontsize=16,fontweight='bold')
    fig.text(.5,.015,'Shared trajectory · fixed class rotations · moving point and recent history',ha='center',fontsize=10,color='#596779')
    verify_text_layout(fig)
    frames=[]
    for t in range(N):
        for update in updates:update(2*t)
        frames.append(capture(fig))
    save('class_separation',frames);plt.close(fig)
    records['rotation_configs']={'planar':planar.to_dict(),'spatial':spatial.to_dict()}
    records['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    records['playback_frame_ms']=40
    records['assets']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.glob('*') if p.suffix in ('.gif','.png')}
    (args.output/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':main()
