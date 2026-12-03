"""Check decision directions, normal training and paired test export without Synapse data."""
import csv
import logging
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from boundary_training import direction_loss
from datasets.multi_organ_aug import MultiOrganRandomGenerator
from datasets.region_mix import OrganRegionMixer, RegionMixDataset, TrainDonorPool
from innovation_audit import ModuleAudit
from models.vmunet import vmamba
from models.vmunet.arg_vss import arg_spec
from models.vmunet.boundary_refinement import (PairwiseBoundaryRefinement, boundary_spec,
                                                 required_boundary_modules)
from models.vmunet.maf56w import AdaptiveScaleFusion
from multi_organ_metrics import binary_metrics
from reference.official_main_loss import CeDiceLoss
from self_check_arg import compact_model, reference_scan
from self_check_maf56w import REQUIRED, initial_identity
from self_check_region_mix import FixtureRawDataset, fixture
from split_guard import synapse_split_manifest


def check_decisions():
    head = PairwiseBoundaryRefinement(4, 9)
    features = torch.zeros(1, 4, 9, 11)
    coarse = torch.full((1, 9, 9, 11), -5.)
    coarse[:, 0] = 0.5
    coarse[:, 6] = 0.
    coarse[:, 0, 0] = 5.
    original, aux = head(features, coarse, return_aux=True)
    assert torch.equal(original, coarse)
    assert not aux['reachable'][:, 0].any()
    with torch.no_grad():
        head.evidence.bias[6] = 1.
    expanded = head(features, coarse)
    assert torch.equal(expanded[:, :, 0], coarse[:, :, 0])
    assert expanded.argmax(1)[:, 1:].eq(6).all()
    assert torch.equal(expanded[:, 2], coarse[:, 2])
    torch.testing.assert_close(expanded[:, 0] + expanded[:, 6], coarse[:, 0] + coarse[:, 6])
    with torch.no_grad():
        head.evidence.bias[0] = 2.
    inverted = coarse.clone()
    inverted[:, 6, 1:] = 1.
    contracted = head(features, inverted)
    assert contracted.argmax(1)[:, 1:].eq(0).all()

    # Suppression and recovery both reward flipping an incorrect coarse label.
    pair = torch.tensor([[[[0, 6, 6]], [[6, 0, 0]]]])
    targets = torch.tensor([[[6, 0, 6]]])
    transfer = torch.tensor([[[0.2, 0.2, 0.2]]], requires_grad=True)
    refined = torch.zeros(1, 9, 1, 3).scatter_add(1, pair, torch.stack((-transfer, transfer), dim=1))
    aux = dict(pair=pair, reachable=torch.ones_like(targets, dtype=torch.bool), transfer=transfer)
    direction_loss(refined, aux, targets).backward()
    assert transfer.grad[0, 0, :2].lt(0).all() and transfer.grad[0, 0, 2] > 0
    aux['reachable'].fill_(False)
    assert direction_loss(refined, aux, targets).item() == 0.
    print('PASS recovery, suppression and preservation have the intended gradients')


def check_attachment():
    net, image = initial_identity('cpu', 32)
    rng = torch.get_rng_state()
    state_keys = set(net.state_dict())
    expected = net(image)
    assert net.enable_boundary_refinement() == boundary_spec()
    assert torch.equal(rng, torch.get_rng_state())
    assert state_keys <= set(net.state_dict())
    assert torch.equal(net(image), expected)
    assert torch.equal(net(image, return_aux=True)['logits'], expected)
    print('PASS standard VMUNet attachment gives exact initial logits and leaves RNG unchanged')


def check_pipeline(engine):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        data, lists, names = fixture(root)
        cases = synapse_split_manifest(lists)['train']['cases']
        pool = TrainDonorPool(data, lists, cases, output_size=(32, 32))
        transform = MultiOrganRandomGenerator((32, 32), preset='v4', probabilities={'region_mix': .2})
        mixer = OrganRegionMixer(pool, probability=.2, refinement='balance')
        dataset = RegionMixDataset(FixtureRawDataset(data, names), transform, mixer)
        loader = torch.utils.data.DataLoader(dataset, batch_size=18, shuffle=True)
        net = compact_model('E2')
        net.vmunet.maf56w = AdaptiveScaleFusion(net.vmunet.embed_dim)
        head = PairwiseBoundaryRefinement(net.vmunet.final_conv.in_channels, 9)
        net.vmunet.boundary_refinement = head
        model = torch.nn.DataParallel(net)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        before = {name: p.detach().clone() for name, p in net.named_parameters()}
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
        config = SimpleNamespace(boundary_spec=boundary_spec(), amp=False, num_classes=9,
                                 arg_experiment='E2', arg_spec=arg_spec('E2'), strict_aug_audit=False,
                                 print_interval=100, audit_dir=str(root / 'audit'), metric_spacing=None,
                                 surface_tolerance=1., input_size_h=32, input_size_w=32)
        audit = ModuleAudit(net, REQUIRED + required_boundary_modules())
        dataset.set_mix_epoch(1)
        engine.train_one_epoch(loader, model, CeDiceLoss(9, [1, 1]), optimizer, scheduler,
                               1, logging.getLogger('boundary'), config, module_audit=audit)
        audit.close()

        for prefix in ('vmunet.patch_embed.', 'vmunet.maf56w.', 'vmunet.final_conv.'):
            assert any(not torch.equal(p, before[name]) for name, p in net.named_parameters()
                       if name.startswith(prefix))
        for name, p in head.named_parameters():
            assert not torch.equal(p, before['vmunet.boundary_refinement.' + name])
        with (root / 'audit/boundary_training_by_organ.csv').open() as f:
            rows = list(csv.DictReader(f))
        assert {r['class_id'] for r in rows} == set('12345678')
        assert all(int(r['reachable_fn']) <= int(r['coarse_fn']) for r in rows)
        raw = FixtureRawDataset(data, names)
        sample = raw[0]
        model.eval()
        coarse, refined = engine.predict_volume(sample['image'], model, (32, 32), 9, capture_coarse=True)
        assert coarse.shape == refined.shape == sample['label'].shape
        np.testing.assert_array_equal(refined, engine.predict_volume(sample['image'], model, (32, 32), 9))
        batch = {key: torch.as_tensor(value)[None] for key, value in sample.items() if key != 'case_name'}
        batch['case_name'] = [sample['case_name']]
        engine.val_one_epoch([sample], [batch], model, 1, logging.getLogger('boundary'),
                              config, test_save_path=None, val_or_test=True)
        with (root / 'audit/boundary_metrics_paired_delta.csv').open() as f:
            pairs = list(csv.DictReader(f))
        assert len(pairs) == 8
        for row in pairs:
            organ = int(row['class_id'])
            assert int(row['refined_pred_voxels']) == (refined == organ).sum()
            assert int(row['coarse_pred_voxels']) == (coarse == organ).sum()
    print('PASS joint parameter updates, organ-level correction audit and paired inference export')


if __name__ == '__main__':
    torch.manual_seed(42)
    torch.set_num_threads(1)
    np.random.seed(42)
    check_decisions()
    utils = ModuleType('utils')
    def legacy_metrics(pred, truth):
        score = binary_metrics(pred, truth)
        return score['dice'], score['hd95']
    utils.calculate_metric_percase = legacy_metrics
    with patch.dict(sys.modules, {'utils': utils}):
        import engine_synapse
    with patch.object(vmamba, 'selective_scan_fn', reference_scan, create=True):
        check_attachment()
        check_pipeline(engine_synapse)
