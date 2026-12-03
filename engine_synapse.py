"""Official training objective + mandatory audit and extended volume evaluation."""
import os
import time
import uuid
import numpy as np
import torch
from torch.cuda.amp import autocast
from scipy import ndimage
from tqdm import tqdm
from utils import calculate_metric_percase
from innovation_audit import AugmentationAudit, append_csv
from multi_organ_metrics import binary_metrics, summarize
from arg_losses import auxiliary_losses
from arg_audit import ARGTrainingAudit
from maf56w_audit import FusionAudit
from boundary_training import BoundaryAudit, direction_loss


def train_one_epoch(train_loader, model, criterion, optimizer, scheduler,
                    epoch, logger, config, scaler=None, module_audit=None):
    start = time.time()
    model.train()
    if module_audit:
        module_audit.reset_counts()
    audit = AugmentationAudit(train_loader.dataset.transform, strict=config.strict_aug_audit)
    arg_audit = ARGTrainingAudit(model.module, config.arg_experiment)
    fusion_audit = FusionAudit(model.module)
    sums = dict(main=0., semantic=0., presence=0., optimization=0.)
    boundary_spec = getattr(config, 'boundary_spec', None)
    required_outputs = {'logits', 'semantic_logits', 'presence_logits', 'diagnostics', 'maf56w'}
    if boundary_spec:
        boundary_audit = BoundaryAudit(config.num_classes)
        required_outputs.add('boundary')
        sums.update(coarse=0., direction=0.)
    total_loss, batches = 0., 0
    for iteration, data in enumerate(train_loader):
        # Consumer-side aggregation works with num_workers=0,32,... alike.
        audit.consume(data)
        optimizer.zero_grad(set_to_none=True)
        device = next(model.parameters()).device
        images = data["image"].to(device, non_blocking=True).float()
        targets = data["label"].to(device, non_blocking=True).long()
        if module_audit:
            module_audit.begin_batch()
        with autocast(enabled=config.amp):
            aux = model(images, return_aux=True)
            if not isinstance(aux, dict) or set(aux) != required_outputs:
                raise RuntimeError('56-W training requires outputs from all enabled modules')
            output = aux['logits']
            if (not isinstance(output, torch.Tensor) or output.ndim != 4 or
                    output.shape[1] != config.num_classes or output.shape[2:] != targets.shape[1:]):
                raise RuntimeError("Expected [B,num_classes,H,W] logits; no auxiliary output is silently ignored")
            main_loss = criterion(output, targets)
            semantic_loss, presence_loss = auxiliary_losses(aux['semantic_logits'], aux['presence_logits'], targets)
            segmentation_loss = main_loss
            if boundary_spec:
                boundary = aux['boundary']
                coarse_loss = criterion(boundary['coarse_logits'], targets)
                correction_loss = direction_loss(output, boundary, targets)
                weight = boundary_spec['coarse_loss_weight']
                segmentation_loss = ((main_loss + weight * coarse_loss) / (1 + weight)
                                     + boundary_spec['direction_loss_weight'] * correction_loss)
                sums['coarse'] += coarse_loss.detach().item()
                sums['direction'] += correction_loss.detach().item()
                boundary_audit.consume(output, boundary, targets)
            loss = (segmentation_loss + config.arg_spec['lambda_semantic'] * semantic_loss
                    + config.arg_spec['lambda_presence'] * presence_loss)
        arg_audit.consume(aux)
        fusion_audit.consume(aux['maf56w'])
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")
        if config.amp:
            scaler.scale(loss).backward()
            if module_audit:
                module_audit.check_batch()
            scaler.unscale_(optimizer)
            arg_audit.gradients()
            fusion_audit.gradients()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if module_audit:
                module_audit.check_batch()
            arg_audit.gradients()
            fusion_audit.gradients()
            optimizer.step()
        total_loss += main_loss.item()
        for key, value in (('main', main_loss), ('semantic', semantic_loss), ('presence', presence_loss), ('optimization', loss)):
            sums[key] += value.detach().item()
        batches += 1
        if iteration % config.print_interval == 0:
            message = f"train: epoch {epoch}, iter:{iteration}, main:{main_loss.item():.4f}, semantic:{semantic_loss.item():.4f}, presence:{presence_loss.item():.4f}, optimization:{loss.item():.4f}, lr:{optimizer.param_groups[0]['lr']}"
            if boundary_spec:
                message += f", coarse:{coarse_loss.item():.4f}, direction:{correction_loss.item():.4f}"
            print(message)
            logger.info(message)
    if not batches:
        raise RuntimeError("Empty training loader")
    audit.finish(epoch, logger, config.audit_dir)
    if hasattr(train_loader.dataset, 'finish_mix_epoch'):
        if train_loader.persistent_workers:
            raise RuntimeError('Epoch balance feedback requires persistent_workers=False')
        train_loader.dataset.finish_mix_epoch(audit.region, epoch, logger, config.audit_dir)
    if module_audit:
        module_audit.finish(epoch, logger, config.audit_dir)
    arg_audit.finish(epoch, logger, config.audit_dir, {k: v/batches for k, v in sums.items()})
    fusion_audit.finish(epoch, logger, config.audit_dir)
    if boundary_spec:
        boundary_audit.finish(epoch, config.audit_dir)
    scheduler.step()
    mean = total_loss/batches
    logger.info("Finish one epoch train: epoch %d loss %.6f time(s) %.2f", epoch, mean, time.time()-start)
    return mean


@torch.no_grad()
def predict_volume(image, model, patch_size, classes, capture_coarse=False):
    device = next(model.parameters()).device
    prediction = np.zeros(image.shape, dtype=np.int64)
    slices = image[None] if image.ndim == 2 else image
    refined_output = prediction[None] if image.ndim == 2 else prediction
    captured = []
    hook = None
    if capture_coarse:
        coarse_prediction = np.zeros_like(prediction)
        coarse_output = coarse_prediction[None] if image.ndim == 2 else coarse_prediction

        def capture(_module, inputs):
            captured.append(inputs[1])

        hook = model.module.vmunet.boundary_refinement.register_forward_pre_hook(capture)
    try:
        for index, plane in enumerate(slices):
            height, width = plane.shape
            if (height, width) != tuple(patch_size):
                plane = ndimage.zoom(plane, (patch_size[0] / height, patch_size[1] / width), order=3)
            tensor = torch.from_numpy(np.ascontiguousarray(plane)).unsqueeze(0).unsqueeze(0).float().to(device)
            captured.clear()
            logits = model(tensor)
            outputs = [(logits, refined_output)]
            if capture_coarse:
                if len(captured) != 1:
                    raise RuntimeError('Expected one boundary refinement call per image')
                outputs.append((captured[0], coarse_output))
            for scores, output in outputs:
                if not isinstance(scores, torch.Tensor) or scores.shape != (1, classes, *patch_size):
                    raise RuntimeError("Unexpected validation output shape")
                mask = scores.argmax(dim=1)[0].cpu().numpy()
                if mask.shape != (height, width):
                    mask = ndimage.zoom(mask, (height / mask.shape[0], width / mask.shape[1]), order=0)
                output[index] = mask
    finally:
        if hook is not None:
            hook.remove()
    return (coarse_prediction, prediction) if capture_coarse else prediction


def voxel_changes(coarse, refined, truth):
    return dict(
        recovered_fn=np.count_nonzero(truth & ~coarse & refined),
        new_fn=np.count_nonzero(truth & coarse & ~refined),
        removed_fp=np.count_nonzero(~truth & coarse & ~refined),
        new_fp=np.count_nonzero(~truth & ~coarse & refined),
    )


def val_one_epoch(test_datasets, test_loader, model, epoch, logger, config,
                  test_save_path, val_or_test=False):
    model.eval()
    rows, legacy, paired = [], [], []
    capture_coarse = bool(val_or_test and getattr(config, "boundary_spec", None))
    split = "test" if val_or_test else "eval"
    evaluation = dict(eval_id=uuid.uuid4().hex[:12],
                      stage=getattr(config, "eval_stage", split),
                      weight_epoch=getattr(config, "eval_weight_epoch", epoch),
                      checkpoint=getattr(config, "eval_checkpoint", "current"))
    with torch.no_grad():
        for data in tqdm(test_loader):
            image = data["image"][0].cpu().numpy()
            label = data["label"][0].cpu().numpy().astype(np.int64)
            if image.shape != label.shape or image.ndim not in (2, 3):
                raise ValueError("Expected matching 2D/3D validation volumes")
            case = data["case_name"][0]
            prediction = predict_volume(image, model, [config.input_size_h, config.input_size_w],
                                        config.num_classes, capture_coarse=capture_coarse)
            if capture_coarse:
                coarse_prediction, prediction = prediction
            spacing = config.metric_spacing[-image.ndim:] if config.metric_spacing else None
            case_legacy = []
            for c in range(1, config.num_classes):
                pred_mask, truth = prediction == c, label == c
                # Unchanged official empty-mask conventions, reported separately.
                old = calculate_metric_percase(pred_mask.copy(), truth.copy())
                case_legacy.append(old)
                metrics = binary_metrics(pred_mask, truth, spacing, tolerance=config.surface_tolerance)
                identifying = dict(epoch=epoch, split=split, **evaluation, case=case, class_id=c,
                                   distance_unit="mm" if spacing else "voxel",
                                   surface_tolerance=config.surface_tolerance)
                rows.append(dict(identifying, legacy_dice=old[0], legacy_hd95=old[1], **metrics))
                if capture_coarse:
                    coarse_mask = coarse_prediction == c
                    coarse = binary_metrics(coarse_mask, truth, spacing, tolerance=config.surface_tolerance)
                    coarse_legacy = calculate_metric_percase(coarse_mask.copy(), truth.copy())
                    record = dict(
                        identifying, gt_voxels=coarse['gt_voxels'],
                        coarse_legacy_dice=coarse_legacy[0], refined_legacy_dice=old[0],
                        coarse_legacy_hd95=coarse_legacy[1], refined_legacy_hd95=old[1],
                        **{f'{stage}_{key}': group[key]
                           for stage, group in (('coarse', coarse), ('refined', metrics))
                           for key in ('dice', 'hd95', 'surface_dice', 'precision', 'recall',
                                       'pred_voxels', 'missed', 'false_positive_only')},
                        **voxel_changes(coarse_mask, pred_mask, truth))
                    for metric in ('legacy_dice', 'legacy_hd95', 'dice', 'hd95', 'recall',
                                   'surface_dice', 'pred_voxels'):
                        before, after = record[f'coarse_{metric}'], record[f'refined_{metric}']
                        record[f'delta_{metric}'] = after - before if np.isfinite(before) and np.isfinite(after) else ''
                    paired.append(record)
            legacy.append(case_legacy)
            if val_or_test and test_save_path:
                import SimpleITK as sitk
                os.makedirs(test_save_path, exist_ok=True)
                arrays = [("pred", prediction), ("img", image), ("gt", label)]
                if capture_coarse:
                    arrays.append(("coarse", coarse_prediction))
                for name, array in arrays:
                    itk = sitk.GetImageFromArray(array.astype(np.float32))
                    physical = spacing or ((config.z_spacing, 1., 1.) if image.ndim == 3 else (1., 1.))
                    itk.SetSpacing(tuple(reversed(physical)))
                    sitk.WriteImage(itk, os.path.join(test_save_path, f"{case}_{name}.nii.gz"))
    if not rows:
        raise RuntimeError("Empty evaluation loader")
    if capture_coarse:
        if len(paired) != len(rows):
            raise RuntimeError('Paired audit did not cover every evaluated organ')
        append_csv(os.path.join(config.audit_dir, "boundary_metrics_paired_delta.csv"), paired)
    if len(legacy) != len(test_datasets):
        raise RuntimeError("Evaluation did not cover every volume")
    summary, macro = summarize(rows, config.num_classes)
    append_csv(os.path.join(config.audit_dir, "metrics_per_case.csv"), rows)
    append_csv(os.path.join(config.audit_dir, "metrics_per_organ.csv"),
               [dict(epoch=epoch, split=split, **evaluation, **row) for row in summary])
    append_csv(os.path.join(config.audit_dir, "metrics_summary.csv"),
               [dict(epoch=epoch, split=split, **evaluation, **macro)])
    for row in summary:
        logger.info("STRICT_METRICS " + str(row))
    logger.info("STRICT_MACRO " + str(macro))
    array = np.asarray(legacy).mean(axis=0)
    for index, pair in enumerate(array, 1):
        logger.info("Mean class %d legacy_dice %.6f legacy_hd95 %.6f", index, pair[0], pair[1])
    mean_dice, mean_hd95 = array.mean(axis=0)
    message = f"eval epoch {epoch} stage={evaluation['stage']} weight_epoch={evaluation['weight_epoch']} checkpoint={evaluation['checkpoint']}: legacy_mean_dice={mean_dice:.6f} legacy_mean_hd95={mean_hd95:.6f}; strict_mean_dice={macro['dice']:.6f}"
    print(message)
    logger.info(message)
    return float(mean_dice), float(mean_hd95)
