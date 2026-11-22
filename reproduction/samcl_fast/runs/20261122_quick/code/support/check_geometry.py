"""Exercise the repaired shared forward/loss/metric path with known geometry."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch
from omegaconf import OmegaConf

from core.data.image_utils import load_image_nii, _load_image_nii_cached
from core.models.base import Base
from core.models.continual_reg import ContinualReg
from core.methods.mer import MER
from core.methods.mersam import MERSAM
from core.methods.sgd import Sgd


class KnownField(torch.nn.Module):
    def __init__(self, field, amplitude):
        super().__init__()
        self.register_buffer('field', field)
        self.amplitude = torch.nn.Parameter(field.new_tensor(amplitude))
        self.decoder = SimpleNamespace()

    def forward(self, images):
        flow = (self.amplitude * self.field).expand(len(images), -1, -1, -1, -1)
        self.decoder.disp = flow
        self.decoder.warped_moving_img = images[:, [1]]
        return flow


class Probe(Base):
    loss_tre = ContinualReg.loss_tre


def run_case(field, amplitude, point_pairs):
    cfg = OmegaConf.create({
        'dataset': {'dim': 3, 'nlst_spacing_mm': [3., 3., 3.], 'keypoint_grid': 'native_v4'},
        'model': {'tre': {'label_center': False, 'coordinate_scale': 2.}, 'ws_loss': {'tre': 1.}},
        'exp': {'mode': 'train'}, 'var': {},
    }, flags={'allow_objects': True})
    model = Probe(cfg).to(field.device)
    model.net = KnownField(field, amplitude)
    model.before_epoch('train')
    batch = {'imgs': field.new_ones(len(point_pairs), 2, *field.shape[2:]),
             'keypoints': point_pairs, 'names': ['NLST_fixture'] * len(point_pairs)}
    output = model(batch)
    metrics = model.get_metrics(batch, output, mode='train')
    metrics['loss_final'].backward()
    gradient = float(model.net.amplitude.grad)
    assert np.isfinite(gradient)
    return {key: float(value) for key, value in metrics.items()}, gradient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    fixed = torch.tensor([[1.25, 2.5, 3.75], [2., 3., 4.5]], dtype=torch.float64, device=args.device)
    shift = fixed.new_tensor([1., 0., 0.])
    field = shift.reshape(1, 3, 1, 1, 1).expand(1, 3, 5, 7, 9)
    records = []
    for amplitude, expected_rms, expected_loss in [(1., 0., 0.), (.5, 1.5, 1.), (.75, .75, .5)]:
        metrics, gradient = run_case(field, amplitude, [torch.stack((fixed, fixed + shift))])
        assert abs(metrics['tre_mean_mm'] - expected_rms) < 1e-8, metrics
        assert abs(metrics['loss_tre'] - expected_loss) < 1e-8, metrics
        if amplitude == .75:
            assert abs(gradient + 2.) < 1e-8, gradient
        records.append(dict(amplitude=amplitude, rms_mm=metrics['tre_mean_mm'],
                            reference_voxel_loss=metrics['loss_tre'], gradient=gradient))
    zero, gradient = run_case(field, 0., [torch.stack((fixed, fixed))])
    assert zero['loss_final'] == zero['tre_mean_mm'] == gradient == 0

    axes = torch.stack(torch.meshgrid(*(torch.arange(n, device=args.device, dtype=torch.float64)
                                       for n in (5, 7, 9)), indexing='ij'))
    slope = fixed.new_tensor([.1, -.2, .3])
    linear = (axes * slope[:, None, None, None])[None]
    metrics, _ = run_case(linear, 1., [torch.stack((fixed, fixed * (1 + slope)))])
    assert metrics['tre_mean_mm'] < 1e-8

    moving = fixed.clone(); moving[0] += shift
    metrics, _ = run_case(field, 0., [torch.stack((fixed, moving)),
                                     torch.stack((fixed[:1], fixed[:1]))])
    assert abs(metrics['tre_mean_mm'] - 3 / (2 * 2**.5)) < 1e-8
    assert abs(metrics['tre_mean_distance_mm'] - .75) < 1e-8
    assert all(model.forward is Base.forward for model in (Sgd, MER, MERSAM))

    image_path = next((Path(__import__('os').environ['LEARN2REG_ROOT']) / 'NLST/valid/images').glob('*_0000.nii.gz'))
    original = nib.load(str(image_path))
    expected = np.asarray(original.get_fdata(), np.float32)
    first, affine, header = load_image_nii(str(image_path))
    np.testing.assert_array_equal(first, expected)
    first.flat[0] += 17; affine[0, 0] += 1; header['descrip'] = 'mutation check'
    second, affine_again, header_again = load_image_nii(str(image_path))
    np.testing.assert_array_equal(second, expected)
    np.testing.assert_array_equal(affine_again, original.affine)
    assert header_again['descrip'] == original.header['descrip']
    assert _load_image_nii_cached.cache_info().hits >= 1
    print(json.dumps(dict(status='PASS', device=args.device, known_translations=records,
                          fractional_linear_field='PASS', zero_error_gradient='PASS',
                          variable_landmark_counts_and_zero_cases='PASS',
                          all_methods_share_repaired_forward=True, immutable_input_cache='PASS'), indent=2))


if __name__ == '__main__':
    main()
