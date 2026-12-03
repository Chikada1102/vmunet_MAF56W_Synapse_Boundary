"""Log training activity and the spatial allocation between fusion branches."""
import os

import torch

from innovation_audit import append_csv
from models.vmunet.maf56w import EXPERIMENT


class FusionAudit:
    def __init__(self, model):
        self.parameters = dict(model.vmunet.maf56w.named_parameters())
        self.initial = {name: param.detach().clone() for name, param in self.parameters.items()}
        self.gradients_by_batch = []
        self.diagnostics_by_batch = []

    @torch.no_grad()
    def consume(self, diagnostics):
        self.diagnostics_by_batch.append(diagnostics)

    @torch.no_grad()
    def gradients(self):
        norms = []
        for name, param in self.parameters.items():
            if param.grad is None:
                raise RuntimeError(f'56-W gradient missing for {name}')
            norms.append(param.grad.detach().float().norm())
        self.gradients_by_batch.append(torch.stack(norms))

    @torch.no_grad()
    def finish(self, epoch, logger, directory):
        gradients = torch.stack(self.gradients_by_batch)
        diagnostics = {
            name: torch.cat([batch[name] for batch in self.diagnostics_by_batch])
            for name in self.diagnostics_by_batch[0]
        }
        if not torch.isfinite(gradients).all() or not all(torch.isfinite(v).all() for v in diagnostics.values()):
            raise RuntimeError('Non-finite 56-W audit statistics')
        summary = dict(epoch=epoch, experiment=EXPERIMENT, batches=len(self.gradients_by_batch),
                       samples=diagnostics['residual_rms'].numel())
        summary.update({name: values.mean().item() for name, values in diagnostics.items()
                        if name not in ('fine_weight_min', 'fine_weight_max')})
        summary['fine_weight_min'] = diagnostics['fine_weight_min'].min().item()
        summary['fine_weight_max'] = diagnostics['fine_weight_max'].max().item()
        summary['max_residual_to_decoder_rms'] = diagnostics['residual_to_decoder_rms'].max().item()
        rows = []
        for idx, (name, param) in enumerate(self.parameters.items()):
            norms = gradients[:, idx]
            rows.append(dict(epoch=epoch, experiment=EXPERIMENT, parameter=name,
                             gradient_steps=len(norms), nonzero_gradient_steps=(norms > 0).sum().item(),
                             mean_gradient_l2=norms.mean().item(),
                             epoch_parameter_change_l2=(param.detach() - self.initial[name]).float().norm().item()))
        append_csv(os.path.join(directory, 'maf_epoch.csv'), [summary])
        append_csv(os.path.join(directory, 'maf_parameters.csv'), rows)
        logger.info('MAF_AUDIT %s', summary)
