"""Selection, variable model counts, serialization and random seed isolation."""
import ast
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
import torch
from evaluation.ablation.anchor_ablation import manual_visualization as manual
from evaluation.ablation.anchor_ablation.manual_plotting import build_scene_figure


def test_exact_scene_lookup_and_errors(tmp_path):
    a,b = tmp_path/'a.npz',tmp_path/'b.npz'
    np.savez(a,episode_index=[881,881],frame_index=[16,17],ego_index=[0,2])
    np.savez(b,episode_index=[826],frame_index=[52],ego_index=[2])
    inventory = [('train',a,881),('test',b,826)]
    scenes = [dict(episode=826,frame=52,ego=2),dict(episode=881,frame=16,ego=0)]
    result = manual.locate_scenes(scenes,inventory)
    assert [row['split'] for row in result] == ['test','train']
    assert result[1]['shard_sample_index'] == 0
    with pytest.raises(ValueError,match='missing'):
        manual.locate_scenes([dict(episode=881,frame=0,ego=0)],inventory)
    with pytest.raises(ValueError,match='ambiguous'):
        manual.locate_scenes(scenes,inventory+[('val',a,881)])


def features():
    return dict(map_polylines=np.array([[[0.,-3.],[35.,-3.]],[[0.,3.],[35.,3.]]]),
                map_valid_mask=np.ones(2,dtype=bool),agent_states=np.zeros((1,10)),
                agent_valid_mask=np.zeros(1,dtype=bool),target_point=np.array([35.,0.]))


def item(index,modes):
    xy = np.stack([np.column_stack((np.linspace(3,30,8),np.linspace(0,i*.3,8))) for i in range(modes)])
    return dict(id=f'm{index}',label=f'Model {index}',strategy='a1',anchors_xy=xy,
                valid=np.ones(modes,dtype=bool),hard_safe=np.arange(modes)%2 == 0,
                diffusion_candidates=xy+.1,diffusion_valid=np.ones(modes,dtype=bool),
                selected_mode=np.asarray(0),selected_raw_xy=xy[0]+.1)


@pytest.mark.parametrize('count',[1,2,4])
def test_grid_and_arrays(tmp_path,count):
    import matplotlib.pyplot as plt
    scene = features()
    items = [item(i,i+2) for i in range(count)]
    expert = items[0]['anchors_xy'][0]
    fig,axes = build_scene_figure(scene,expert,items,title='Scene')
    try:
        assert axes.shape == (2,count)
        assert len(axes[0,0].child_axes) == 1
        limits = [(ax.get_xlim(),ax.get_ylim()) for ax in axes.ravel()]
        assert all(lim == limits[0] for lim in limits)
        for col in range(count):
            assert axes[0,col].texts[0].get_text() == axes[1,col].texts[0].get_text()
        fig.savefig(tmp_path/'figure.png')
    finally:
        plt.close(fig)
    sample = ({k:torch.as_tensor(v) for k,v in scene.items()},{'trajectory':torch.as_tensor(expert)},{})
    manual.save_scene_data(tmp_path/'scene',sample,items)
    with np.load(tmp_path/'scene.npz',allow_pickle=False) as archive:
        assert archive['model_ids'].tolist() == [f'm{i}' for i in range(count)]
        np.testing.assert_array_equal(archive['model__m0__selected_raw_xy'],items[0]['selected_raw_xy'])


def test_plot_independence():
    from evaluation.ablation.anchor_ablation import manual_plotting
    tree = ast.parse(Path(manual_plotting.__file__).read_text(encoding='utf-8-sig'))
    for node in ast.walk(tree):
        if isinstance(node,ast.ImportFrom):
            assert node.module != 'visualization'
        elif isinstance(node,ast.Import):
            assert all(not alias.name.endswith('.visualization') for alias in node.names)


def test_model_order_rng_isolation():
    class Model:
        anchors_config = {'strategy':'a1'}
        def _prepare_anchors(self,features,context):
            return dict(coarse_controls=torch.zeros(1,2,40,2),coarse_trajectories=torch.ones(1,2,8,2))
        def _all_predictions(self,controls,prepared,context):
            return {'poses':torch.cat((torch.zeros(1,2,1,3),torch.nn.functional.pad(controls,(0,1))),dim=2)}
        def _sample_controls(self,prepared,generator):
            return torch.rand(1,2,40,2,generator=generator)+torch.rand(1)
        def _select_candidate_mode(self,*args):
            return dict(selected_mode=torch.tensor([0]),candidate_safe_mask=torch.ones(1,2,dtype=torch.bool))
    sample = ({'ego_state':torch.zeros(2)},{key:torch.zeros(1) for key in manual.K2_CONTEXT},{})
    def safety(features,xy,**kwargs):
        return {'hard_safe':torch.ones(xy.shape[:2],dtype=torch.bool)}
    with patch.object(manual,'geometry_valid_mask',return_value=torch.ones(1,2,dtype=torch.bool)), \
         patch('highway_env.planner.anchor_scoring.safety.anchor_safety_cost',side_effect=safety):
        def evaluate(order):
            return {name:manual.evaluate_scene(Model(),sample,teacher={},seed=5,device=torch.device('cpu')) for name in order}
        before,after = evaluate(['a','b']),evaluate(['c','b','a'])
        for name in ('a','b'):
            np.testing.assert_array_equal(before[name]['diffusion_candidates'],after[name]['diffusion_candidates'])


def test_config_validation():
    base = dict(dataset_root='data',output_dir='G:/all_merge/outputs/example',models=[dict(id='a',checkpoint='a.pt')],
                scenes=[dict(episode=881,frame=16,ego=0)])
    assert manual.validate_config(base)['split'] == 'all'
    with pytest.raises(ValueError,match='Duplicate model'):
        manual.validate_config(dict(base,models=base['models']*2))
    with pytest.raises(ValueError,match='nonnegative integer'):
        manual.validate_config(dict(base,scenes=[dict(episode=881,frame=1.5,ego=0)]))

@pytest.mark.parametrize('source',['polynomial','trucksim_closed_loop'])
def test_selected_decoder_matches_raw_dataset(tmp_path,source):
    from tests.test_raw_anchor_dataset import create_raw
    from data_pipeline.raw_expert_dataset import RawExpertDataset
    create_raw(tmp_path)
    inventory = manual.build_inventory(tmp_path,'all')
    # Choose one episode from each split, in a deliberately different order.
    selected = [next(row for row in inventory if row[0] == name) for name in ('test','train','val')]
    scenes = [dict(episode=row[2],frame=5,ego=2) for row in selected]
    locations = manual.locate_scenes(scenes,inventory)
    ds = manual.SelectedSceneDataset(locations,source)
    assert len(ds.shard_paths) == 3
    for index,(split,_,episode) in enumerate(selected):
        raw = RawExpertDataset(tmp_path,split,include_platoon_reference=True,trajectory_source=source)
        expected = next(raw[j] for j in range(len(raw)) if raw[j][2]['episode_index'] == episode
                        and raw[j][2]['frame_index'] == 5 and raw[j][2]['ego_index'] == 2)
        actual = ds[index]
        for group in (0,1):
            for key in expected[group]:
                torch.testing.assert_close(actual[group][key],expected[group][key])
        assert actual[2] == expected[2]


def test_checkpoint_missing_dependencies_fail_early(tmp_path):
    missing = tmp_path/'missing.pt'
    with pytest.raises(FileNotFoundError,match='diffusion checkpoint missing'):
        manual.preflight_model(dict(id='a3',checkpoint=str(missing)),'polynomial')
    path = tmp_path/'a3.pt'
    torch.save(dict(anchors_config=dict(strategy='a3',scorer_checkpoint=str(missing))),path)
    with pytest.raises(FileNotFoundError,match='scorer_checkpoint missing'):
        manual.preflight_model(dict(id='a3',checkpoint=str(path)),'polynomial')
