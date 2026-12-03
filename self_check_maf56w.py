"""Verify 56-W with CPU autograd and the native CUDA scan when available."""
import argparse
import csv
import importlib.util
import logging
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from arg_losses import auxiliary_losses
from datasets.multi_organ_aug import MultiOrganRandomGenerator
from datasets.region_mix import OrganRegionMixer, RegionMixDataset, TrainDonorPool
from innovation_audit import ModuleAudit
from models.vmunet import vmamba
from models.vmunet.arg_vss import arg_spec, required_arg_modules
from models.vmunet.maf56w import AdaptiveScaleFusion, fusion_spec, required_fusion_modules
from models.vmunet.vmunet import VMUNet
from reference.official_main_loss import CeDiceLoss
from self_check_arg import compact_model, reference_scan
from self_check_region_mix import FixtureRawDataset, fixture
from split_guard import synapse_split_manifest


REQUIRED = ['vmunet'] + required_arg_modules('E2') + required_fusion_modules()
FUSION_PARAMETERS = {
    'fine.weight', 'coarse.weight', 'projection.weight',
    'scale_logits.weight', 'scale_logits.bias',
}


def initial_identity(device, size):
    model = VMUNet(num_classes=9, depths=[2, 2, 2, 2], depths_decoder=[2, 2, 2, 1],
                   drop_path_rate=0.2)
    model.enable_arg('E2')
    state = torch.get_rng_state()
    original_keys = set(model.state_dict())
    assert model.enable_maf56w() == fusion_spec()
    assert torch.equal(state, torch.get_rng_state())
    assert set(model.state_dict()) - original_keys == {
        f'vmunet.maf56w.{name}' for name in FUSION_PARAMETERS
    }
    model.to(device).eval()
    image = torch.randn(1, 1, size, size, device=device)
    module = model.vmunet.maf56w
    with torch.no_grad():
        del model.vmunet.maf56w
        expected = model(image)
        model.vmunet.maf56w = module
        with patch.object(module, 'forward', wraps=module.forward) as call:
            out = model(image, return_aux=True)
        shallow, decoder = call.call_args.args
        assert shallow.shape == decoder.shape == (1, size // 4, size // 4, 96)
        assert out['logits'].shape == (1, 9, size, size)
        assert torch.equal(out['logits'], expected)
        assert torch.equal(model(image), expected)
        diagnostics = out['maf56w']
        assert diagnostics['residual_rms'].count_nonzero().item() == 0
        assert diagnostics['fine_weight'].eq(0.5).all()
        assert diagnostics['coarse_weight'].eq(0.5).all()
        assert diagnostics['fine_weight_spatial_std'].eq(0).all()

        # Check the actual branch mix with a nonzero projection.
        channels = decoder.shape[-1]
        identity = torch.eye(channels, device=device).view(channels, channels, 1, 1)
        module.projection.weight.copy_(identity)
        encoder = shallow.permute(0, 3, 1, 2)
        fine, coarse = module.fine(encoder), module.coarse(encoder)
        expected_f = decoder + module.projection(0.5 * fine + 0.5 * coarse).permute(0, 2, 3, 1)
        assert torch.equal(module(shallow, decoder), expected_f)
        module.scale_logits.bias.fill_(20.0)
        expected_w = decoder + module.projection(0.75 * fine + 0.25 * coarse).permute(0, 2, 3, 1)
        weighted, weights = module(shallow, decoder, return_aux=True)
        assert torch.equal(weighted, expected_w)
        assert weights['fine_weight'].eq(0.75).all() and weights['coarse_weight'].eq(0.25).all()
        module.scale_logits.bias.zero_()
        module.projection.weight.zero_()
    return model, image


def cpu_training_check():
    # Stub only the unused validation metric dependency on the CPU host.
    utils = ModuleType('utils')

    def unexpected_metric(*_args, **_kwargs):
        raise AssertionError('Training called a test metric')

    utils.calculate_metric_percase = unexpected_metric
    with patch.dict(sys.modules, {'utils': utils}):
        spec = importlib.util.spec_from_file_location('maf56w_engine_test', Path(__file__).with_name('engine_synapse.py'))
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)

    with tempfile.TemporaryDirectory() as tmp, patch.object(vmamba, 'selective_scan_fn', reference_scan, create=True):
        root = Path(tmp)
        data, lists, names = fixture(root)
        train_cases = synapse_split_manifest(lists)['train']['cases']
        pool = TrainDonorPool(data, lists, train_cases, output_size=(32, 32))
        transform = MultiOrganRandomGenerator((32, 32), preset='v4', probabilities={'region_mix': .2})
        mixer = OrganRegionMixer(pool, probability=.2, refinement='balance')
        dataset = RegionMixDataset(FixtureRawDataset(data, names), transform, mixer)
        loader = torch.utils.data.DataLoader(dataset, batch_size=18, shuffle=True, num_workers=0)
        net = compact_model('E2')
        net.vmunet.maf56w = AdaptiveScaleFusion(net.vmunet.embed_dim)
        model = nn.DataParallel(net)
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=1e-5)
        audit_dir = root / 'audit'
        config = SimpleNamespace(strict_aug_audit=False, arg_experiment='E2', arg_spec=arg_spec('E2'),
                                 amp=False, num_classes=9, print_interval=100, audit_dir=str(audit_dir))
        audit = ModuleAudit(net, REQUIRED)
        np.random.seed(42)
        for epoch in (1, 2):
            dataset.set_mix_epoch(epoch)
            main_loss = engine.train_one_epoch(loader, model, CeDiceLoss(9, [1, 1]), opt, scheduler,
                                               epoch, logging.getLogger('56-W'), config, module_audit=audit)
            with (audit_dir / 'training_losses.csv').open() as f:
                row = list(csv.DictReader(f))[-1]
            assert abs(main_loss - float(row['main'])) < 1e-6
            expected = main_loss + .1 * float(row['semantic']) + .05 * float(row['presence'])
            assert abs(expected - float(row['optimization'])) < 1e-6
            assert mixer.state_dict()['balance']['completed_epochs'] == epoch
        audit.close()

        with (audit_dir / 'maf_parameters.csv').open() as f:
            rows = [row for row in csv.DictReader(f) if row['epoch'] == '2']
        assert {row['parameter'] for row in rows} == FUSION_PARAMETERS
        assert all(int(row['nonzero_gradient_steps']) == len(loader) for row in rows)
        assert all(float(row['epoch_parameter_change_l2']) > 0 for row in rows)
        with (audit_dir / 'maf_epoch.csv').open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2 and all(int(row['samples']) == len(dataset) for row in rows)
        for row in rows:
            assert row['experiment'] == '56-W'
            assert 0.25 <= float(row['fine_weight_min']) <= float(row['fine_weight_max']) <= 0.75
            assert abs(float(row['fine_weight']) + float(row['coarse_weight']) - 1.0) < 1e-6
        assert float(rows[-1]['fine_weight_spatial_std']) > 0
        assert float(rows[-1]['residual_to_decoder_rms']) > 0
        restored = compact_model('E2')
        restored.vmunet.maf56w = AdaptiveScaleFusion(restored.vmunet.embed_dim)
        restored.load_state_dict(net.state_dict(), strict=True)
        x = torch.randn(1, 1, 32, 32)
        with torch.no_grad():
            assert torch.equal(net.eval()(x), restored.eval()(x))
    print('PASS 56-W engine: online balance, unchanged E2 loss, all branch updates, audit and checkpoint restore')


def native_check():
    if not torch.cuda.is_available() or not callable(getattr(vmamba, 'selective_scan_fn', None)):
        raise RuntimeError('56-W requires CUDA and the compiled mamba_ssm selective_scan_fn')
    net, image = initial_identity('cuda', 224)
    net.train()
    model = nn.DataParallel(net, device_ids=[0])
    target = torch.randint(0, 9, (1, 224, 224), device='cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    hooks = ModuleAudit(net, REQUIRED)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        hooks.begin_batch()
        output = model(image, return_aux=True)
        sem, presence = auxiliary_losses(output['semantic_logits'], output['presence_logits'], target)
        loss = CeDiceLoss(9, [1, 1])(output['logits'], target) + .1 * sem + .05 * presence
        assert torch.isfinite(loss)
        loss.backward()
        hooks.check_batch()
        for param in net.vmunet.maf56w.parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all()
            if step == 1:
                assert param.grad.norm() > 0
        optimizer.step()
    hooks.close()
    print('PASS native CUDA 224×224: aligned 56×56 features, initial output identity and all branch gradients')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda-required', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    if args.cuda_required or torch.cuda.is_available():
        native_check()
    else:
        with patch.object(vmamba, 'selective_scan_fn', reference_scan, create=True):
            initial_identity('cpu', 32)
        print('PASS full VM-UNet Small CPU reference: E2 output/RNG identity and complementary branch mix')
        cpu_training_check()
        print('SKIP native CUDA on CPU-only host')
